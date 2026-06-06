import json
import re
import sys
from pathlib import Path
from typing import Optional

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    ANTHROPIC_API_KEY,
    CAGR_END_YEAR,
    CAGR_START_YEAR,
    COMPANIES,
    NARRATIVE_TARGET_FYS,
)
from metrics.compute import compute_metrics
from synthesis.engine import _classify_route, _infer_tickers_from_query

_NARRATIVE_QUESTIONS_PATH = Path(__file__).parent / "narrative_questions.yaml"
_EVAL_RESULTS_PATH = Path(__file__).parent.parent / "data" / "eval_results.json"

_XBRL_QUESTION_TEMPLATES = {
    "revenue": "What was {company} total revenue in FY{year}?",
    "gross_margin": "What was {company} gross margin in FY{year}?",
    "operating_margin": "What was {company} operating margin in FY{year}?",
    "net_margin": "What was {company} net margin in FY{year}?",
    "fcf": "What was {company} free cash flow in FY{year}?",
}

_YOY_QUESTION_TEMPLATES = {
    "revenue_yoy_growth": "What was the change in {company} revenue from FY{prior} to FY{year}?",
    "gross_margin": "What was the change in {company} gross margin from FY{prior} to FY{year}?",
    "operating_margin": "What was the change in {company} operating margin from FY{prior} to FY{year}?",
}

_CITATION_RE = re.compile(r"\[(?:concept|chunk_id|accession)=[^\]]+\]")
_NUMBER_RE = re.compile(r"\$?([\d,]+\.?\d*)\s*[BbMmKk%]?")
_CITED_CHUNK_RE = re.compile(r"\[chunk_id=([^\]]+)\]")

_STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "are", "in", "of", "to", "and", "or",
    "for", "on", "at", "by", "its", "it", "this", "that", "with", "from", "as",
    "be", "been", "has", "had", "have", "not", "what", "how", "why", "did", "do",
    "does", "their", "which", "also", "than", "more", "over", "per", "up", "down",
}


def _auto_generate_questions(results: dict) -> list[dict]:
    questions = []
    qid = 0

    for ticker, info in COMPANIES.items():
        company = info["name"]
        for fy in NARRATIVE_TARGET_FYS:
            if fy not in results.get(ticker, {}):
                continue
            metrics = results[ticker][fy]

            for metric, template in _XBRL_QUESTION_TEMPLATES.items():
                val = metrics.get(metric, {}).get("value")
                if val is None:
                    continue
                qid += 1
                questions.append({
                    "id": f"x{qid}",
                    "question": template.format(company=company, year=fy),
                    "expected_route": "xbrl",
                    "ticker": ticker,
                    "fiscal_year": fy,
                    "should_abstain": False,
                    "key_metric": metric,
                    "expected_value": val,
                    "category": "factual_xbrl",
                })

            for metric, template in _YOY_QUESTION_TEMPLATES.items():
                prior_fy = fy - 1
                if prior_fy not in results.get(ticker, {}):
                    continue
                val = metrics.get(metric, {}).get("value")
                if val is None:
                    continue
                qid += 1
                questions.append({
                    "id": f"y{qid}",
                    "question": template.format(company=company, year=fy, prior=prior_fy),
                    "expected_route": "xbrl",
                    "ticker": ticker,
                    "fiscal_year": fy,
                    "should_abstain": False,
                    "key_metric": metric,
                    "expected_value": val,
                    "category": "yoy_comparison",
                })

    return questions


def _load_narrative_questions() -> list[dict]:
    with open(_NARRATIVE_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    for q in data["questions"]:
        q.setdefault("key_metric", None)
        q.setdefault("expected_value", None)
        if q.get("should_abstain"):
            cat = "abstain"
        else:
            cat = {"hybrid": "hybrid", "comparison": "comparison"}.get(q["expected_route"], "narrative")
        q["category"] = cat
    return data["questions"]


def _score_route(question: dict, route: str) -> bool:
    return route == question["expected_route"]


def _score_grounding(answer_text: Optional[str]) -> float:
    if not answer_text:
        return 0.0
    sentences = [s.strip() for s in re.split(r"[.!?]", answer_text) if s.strip()]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if _CITATION_RE.search(s))
    return round(cited / len(sentences), 3)


def _score_retrieval_precision(sources: list, expected_ticker: Optional[str]) -> Optional[float]:
    if not expected_ticker or not sources:
        return None
    matched = sum(1 for s in sources if isinstance(s, str) and s.startswith(f"{expected_ticker}_"))
    return round(matched / len(sources), 3)


def _score_answer_groundedness(answer_text: Optional[str], chunks: list) -> Optional[float]:
    if not answer_text or not chunks:
        return None
    answer_tokens = {
        w for w in re.findall(r'\w+', answer_text.lower())
        if w not in _STOPWORDS and len(w) > 2
    }
    if not answer_tokens:
        return None
    chunk_tokens: set = set()
    for c in chunks:
        chunk_tokens.update(
            w for w in re.findall(r'\w+', c.get("text", "").lower()) if len(w) > 2
        )
    if not chunk_tokens:
        return None
    overlap = answer_tokens & chunk_tokens
    return round(len(overlap) / len(answer_tokens), 3)


def _score_citation_validity(answer_text: Optional[str], sources: list) -> Optional[float]:
    if not answer_text:
        return None
    cited_ids = _CITED_CHUNK_RE.findall(answer_text)
    if not cited_ids:
        return None
    valid = sum(1 for cid in cited_ids if cid in sources)
    return round(valid / len(cited_ids), 3)


def _score_hallucination(answer_text: Optional[str], expected_value, metric: Optional[str]) -> Optional[bool]:
    if not answer_text or expected_value is None or metric is None:
        return None
    if metric in {"gross_margin", "operating_margin", "net_margin", "revenue_yoy_growth", "revenue_cagr"}:
        pct = expected_value * 100
        pattern = re.compile(r"([\d]+\.?\d*)\s*%")
        matches = pattern.findall(answer_text)
        if not matches:
            return None
        for m in matches:
            stated = float(m)
            if abs(stated - pct) / max(abs(pct), 1e-9) <= 0.01:
                return False
        return True
    elif metric in {"revenue", "fcf"}:
        b_val = expected_value / 1e9
        pattern = re.compile(r"\$?([\d,]+\.?\d*)\s*[Bb]")
        matches = pattern.findall(answer_text)
        if not matches:
            return None
        for m in matches:
            stated = float(m.replace(",", ""))
            if abs(stated - b_val) / max(abs(b_val), 1e-9) <= 0.01:
                return False
        return True
    return None


def _run_question(question: dict, dry_run: bool) -> dict:
    route = _classify_route(question["question"])
    route_correct = _score_route(question, route)

    both_tickers_found = None
    if question["expected_route"] == "comparison":
        detected = _infer_tickers_from_query(question["question"])
        both_tickers_found = len(detected) >= 2

    result_entry = {
        "id": question["id"],
        "category": question["category"],
        "question": question["question"],
        "expected_route": question["expected_route"],
        "actual_route": route,
        "route_correct": route_correct,
        "should_abstain": question.get("should_abstain", False),
        "abstained": None,
        "abstain_correct": None,
        "grounding_rate": None,
        "answer_groundedness": None,
        "citation_validity": None,
        "retrieval_precision": None,
        "hallucinated": None,
        "both_tickers_found": both_tickers_found,
        "answer": None,
        "dry_run": dry_run,
    }

    if dry_run:
        return result_entry

    from synthesis.engine import answer as synthesize
    ticker = question.get("ticker")
    fy = question.get("fiscal_year")
    res = synthesize(question["question"], ticker=ticker, fiscal_year=fy)

    from retrieval.pipeline import _load_artifacts, _chunks as _all_chunks
    _load_artifacts()
    sources = res.get("sources", [])
    retrieved_chunks = [c for c in (_all_chunks or []) if c.get("chunk_id") in set(sources)]

    result_entry["abstained"] = res["abstained"]
    result_entry["abstain_correct"] = res["abstained"] == question.get("should_abstain", False)
    result_entry["answer"] = res.get("answer")
    result_entry["grounding_rate"] = _score_grounding(res.get("answer"))
    result_entry["answer_groundedness"] = _score_answer_groundedness(res.get("answer"), retrieved_chunks)
    result_entry["citation_validity"] = _score_citation_validity(res.get("answer"), sources)
    result_entry["retrieval_precision"] = _score_retrieval_precision(sources, question.get("ticker"))
    result_entry["hallucinated"] = _score_hallucination(
        res.get("answer"),
        question.get("expected_value"),
        question.get("key_metric"),
    )

    return result_entry


def run_eval(dry_run: bool = False) -> dict:
    if not dry_run and not ANTHROPIC_API_KEY:
        raise EnvironmentError("ANTHROPIC_API_KEY required for full eval. Use dry_run=True to test routing only.")

    results = compute_metrics()
    auto_questions = _auto_generate_questions(results)
    narrative_questions = _load_narrative_questions()
    all_questions = auto_questions + narrative_questions

    scored = [_run_question(q, dry_run) for q in all_questions]

    total = len(scored)
    route_correct = sum(1 for s in scored if s["route_correct"])
    grounding_scores = [s["grounding_rate"] for s in scored if s["grounding_rate"] is not None]
    groundedness_scores = [s["answer_groundedness"] for s in scored if s["answer_groundedness"] is not None]
    citation_validity_scores = [s["citation_validity"] for s in scored if s["citation_validity"] is not None]
    precision_scores = [s["retrieval_precision"] for s in scored if s["retrieval_precision"] is not None]
    hallucination_flags = [s for s in scored if s["hallucinated"] is True]
    abstain_checks = [s for s in scored if s["abstain_correct"] is not None]

    summary = {
        "total_questions": total,
        "auto_generated": len(auto_questions),
        "hand_written": len(narrative_questions),
        "dry_run": dry_run,
        "route_accuracy": round(route_correct / total, 3) if total else 0,
        "avg_grounding_rate": round(sum(grounding_scores) / len(grounding_scores), 3) if grounding_scores else None,
        "avg_answer_groundedness": round(sum(groundedness_scores) / len(groundedness_scores), 3) if groundedness_scores else None,
        "avg_citation_validity": round(sum(citation_validity_scores) / len(citation_validity_scores), 3) if citation_validity_scores else None,
        "avg_retrieval_precision": round(sum(precision_scores) / len(precision_scores), 3) if precision_scores else None,
        "hallucination_count": len(hallucination_flags),
        "hallucination_rate": round(len(hallucination_flags) / total, 3) if total else 0,
        "abstain_accuracy": round(sum(1 for s in abstain_checks if s["abstain_correct"]) / len(abstain_checks), 3) if abstain_checks else None,
        "categories": {},
    }

    cmp_items = [s for s in scored if s["category"] == "comparison"]
    cmp_should_answer = [s for s in cmp_items if not s["should_abstain"] and s["abstained"] is not None]
    summary["comparison_both_tickers_pct"] = (
        round(sum(1 for s in cmp_items if s.get("both_tickers_found")) / len(cmp_items), 3)
        if cmp_items else None
    )
    summary["comparison_answer_rate"] = (
        round(sum(1 for s in cmp_should_answer if not s["abstained"]) / len(cmp_should_answer), 3)
        if cmp_should_answer else None
    )

    for cat in {"factual_xbrl", "yoy_comparison", "narrative", "hybrid", "comparison", "abstain"}:
        cat_items = [s for s in scored if s["category"] == cat]
        if not cat_items:
            continue
        summary["categories"][cat] = {
            "count": len(cat_items),
            "route_accuracy": round(sum(1 for s in cat_items if s["route_correct"]) / len(cat_items), 3),
        }

    output = {"summary": summary, "questions": scored}
    _EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Test routing only, no LLM calls")
    args = parser.parse_args()

    output = run_eval(dry_run=args.dry_run)
    s = output["summary"]
    print(f"\n=== Eval Summary ({'dry run' if s['dry_run'] else 'full'}) ===")
    print(f"Total questions : {s['total_questions']} ({s['auto_generated']} auto + {s['hand_written']} hand-written)")
    print(f"Route accuracy  : {s['route_accuracy']*100:.1f}%")
    if s["avg_grounding_rate"] is not None:
        print(f"Grounding rate  : {s['avg_grounding_rate']*100:.1f}%")
    if s.get("avg_answer_groundedness") is not None:
        print(f"Ans groundedness: {s['avg_answer_groundedness']*100:.1f}%")
    if s.get("avg_citation_validity") is not None:
        print(f"Citation valid  : {s['avg_citation_validity']*100:.1f}%")
    if s.get("avg_retrieval_precision") is not None:
        print(f"Retrieval prec  : {s['avg_retrieval_precision']*100:.1f}%")
    print(f"Hallucinations  : {s['hallucination_count']}")
    if s.get("comparison_both_tickers_pct") is not None:
        print(f"Cmp ticker det. : {s['comparison_both_tickers_pct']*100:.1f}%")
    if s.get("comparison_answer_rate") is not None:
        print(f"Cmp answer rate : {s['comparison_answer_rate']*100:.1f}%")
    print(f"Results written : {_EVAL_RESULTS_PATH}")

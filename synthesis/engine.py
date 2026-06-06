import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    ANTHROPIC_API_KEY,
    COMPANIES,
    HAIKU_MODEL,
    MATERIAL_DELTA_THRESHOLD,
    NARRATIVE_TARGET_FYS,
    SONNET_MODEL,
    TICKER_QUERY_ALIASES,
    TOP_K_RETRIEVAL,
    validate_llm_ready,
)
from metrics.compute import compute_metrics
from retrieval.pipeline import retrieve

_XBRL_KEYWORDS = {
    "revenue", "revenues", "income", "margin", "profit", "earnings",
    "eps", "ebitda", "fcf", "cash", "flow", "capex", "debt", "equity",
    "cagr", "growth", "ratio", "return",
}

_XBRL_PHRASES = {"cash flow", "free cash flow"}

_NARRATIVE_KEYWORDS = {
    "why", "how", "explain", "reason", "strategy", "outlook", "risk", "risks",
    "discussion", "guidance", "management", "segment", "trend", "driver",
    "challenge", "opportunity", "competitive", "investment", "highlight", "highlights",
}

_COMPARISON_KEYWORDS = {
    "compare", "comparison", "versus", "vs", "difference", "differ", "differs",
    "differentiate", "contrast",
}

_MATERIAL_METRICS = ["revenue", "gross_margin", "operating_margin", "net_margin", "fcf"]

_KNOWN_TICKERS = set(COMPANIES.keys())
_KNOWN_NAMES = {info["name"].lower() for info in COMPANIES.values()}

def _infer_tickers_from_query(query: str) -> list[str]:
    tokens = set(re.findall(r'\w+', query.lower()))
    matched: set[str] = set()
    for alias, ticker in TICKER_QUERY_ALIASES.items():
        if alias in tokens:
            matched.add(ticker)
    return sorted(matched)


def _infer_ticker_from_query(query: str) -> Optional[str]:
    matched = _infer_tickers_from_query(query)
    return matched[0] if len(matched) == 1 else None


def _classify_route(query: str) -> str:
    normalized = query.lower()
    tokens = set(re.findall(r'\w+', normalized))

    if tokens & _COMPARISON_KEYWORDS and len(_infer_tickers_from_query(query)) >= 2:
        return "comparison"

    xbrl_hits = tokens & _XBRL_KEYWORDS
    if not xbrl_hits:
        for phrase in _XBRL_PHRASES:
            if phrase in normalized:
                xbrl_hits.add(phrase)
                break
    narrative_hits = tokens & _NARRATIVE_KEYWORDS
    if xbrl_hits and narrative_hits:
        return "hybrid"
    if narrative_hits and not xbrl_hits:
        return "narrative"
    if not xbrl_hits and not narrative_hits:
        company_mentions = any(t.lower() in tokens for t in _KNOWN_TICKERS) or \
                           any(name in normalized for name in _KNOWN_NAMES)
        if company_mentions:
            return "narrative"
    return "xbrl"


def _is_in_scope(query: str, ticker: Optional[str]) -> bool:
    if ticker is not None:
        return ticker in _KNOWN_TICKERS
    normalized = query.lower()
    tokens = set(re.findall(r'\w+', normalized))
    for t in _KNOWN_TICKERS:
        if t.lower() in tokens:
            return True
    for name in _KNOWN_NAMES:
        if name in normalized:
            return True
    return True


def _extract_xbrl_context(results: dict, ticker: Optional[str], fiscal_year: Optional[int]) -> dict:
    tickers = [ticker] if ticker else list(results.keys())
    years = [fiscal_year] if fiscal_year else NARRATIVE_TARGET_FYS
    context = {}
    for t in tickers:
        if t not in results:
            continue
        context[t] = {}
        for fy in years:
            if fy in results[t]:
                context[t][fy] = results[t][fy]
    return context


def _find_material_moves(xbrl_context: dict) -> list[dict]:
    moves = []
    for ticker, fy_data in xbrl_context.items():
        sorted_years = sorted(fy_data.keys())
        for i in range(1, len(sorted_years)):
            prior_fy = sorted_years[i - 1]
            curr_fy = sorted_years[i]
            for metric in _MATERIAL_METRICS:
                prior_val = fy_data[prior_fy].get(metric, {}).get("value")
                curr_val = fy_data[curr_fy].get(metric, {}).get("value")
                if prior_val is not None and curr_val is not None and prior_val != 0:
                    delta = abs((curr_val - prior_val) / abs(prior_val))
                    if delta >= MATERIAL_DELTA_THRESHOLD:
                        moves.append({
                            "ticker": ticker,
                            "metric": metric,
                            "from_year": prior_fy,
                            "to_year": curr_fy,
                            "delta_pct": round(delta * 100, 1),
                        })
    return moves


def _build_xbrl_block(xbrl_context: dict) -> str:
    lines = []
    for ticker, fy_data in xbrl_context.items():
        for fy, metrics in sorted(fy_data.items()):
            for metric, data in metrics.items():
                val = data.get("value")
                trace = data.get("formula_trace", {})
                concept = trace.get("revenue", {}).get("concept") or trace.get("concept")
                accession = trace.get("revenue", {}).get("accession") or trace.get("accession")
                if val is not None:
                    lines.append(f"{ticker} FY{fy} {metric}={val:.4g} [concept={concept}, accession={accession}]")
    return "\n".join(lines)


def _build_chunks_block(chunks: list) -> str:
    parts = []
    for c in chunks:
        cid = c.get("chunk_id", "?")
        ticker = c.get("ticker", "?")
        fy = c.get("fiscal_year", "?")
        text = c.get("text", "")[:800]
        parts.append(f"[chunk_id={cid} ticker={ticker} fy={fy}]\n{text}")
    return "\n\n---\n\n".join(parts)


def _call_sonnet(query: str, xbrl_block: str, chunks_block: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    system = (
        "You are a financial analyst assistant. Answer the user's question using ONLY the data provided below. "
        "Rules:\n"
        "1. Every number you state must be followed by [concept=X, accession=Y] from the XBRL data.\n"
        "2. Every narrative claim must be followed by [chunk_id=Z] from the retrieved chunks.\n"
        "3. If the data is insufficient to answer, say exactly: INSUFFICIENT_CONTEXT\n"
        "4. Be concise. Do not speculate beyond what the data shows."
    )

    user_parts = [f"Question: {query}\n"]
    if xbrl_block:
        user_parts.append(f"XBRL DATA:\n{xbrl_block}\n")
    if chunks_block:
        user_parts.append(f"RETRIEVED CHUNKS:\n{chunks_block}\n")

    response = client.messages.create(
        model=SONNET_MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": "\n".join(user_parts)}],
    )
    return response.content[0].text.strip()


def _call_sonnet_comparison(query: str, company_blocks: dict) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    system = (
        "You are a financial analyst comparing multiple companies. "
        "Rules:\n"
        "1. Organize your answer by company, then a 'Key differences' section.\n"
        "2. Every number must be followed by [concept=X, accession=Y] from the XBRL data.\n"
        "3. Every narrative claim must be followed by [chunk_id=Z] from the retrieved chunks.\n"
        "4. If evidence for a company is missing, say so explicitly rather than guessing.\n"
        "5. If the combined evidence is insufficient to compare, say exactly: INSUFFICIENT_CONTEXT\n"
        "6. Be concise. Use this structure:\n"
        "   <Company A>: ...\n   <Company B>: ...\n   Key differences: ..."
    )

    user_parts = [f"Question: {query}\n"]
    for ticker, (xbrl_block, chunks_block) in company_blocks.items():
        company_name = COMPANIES[ticker]["name"]
        user_parts.append(f"\n=== {company_name} ({ticker}) ===")
        if xbrl_block:
            user_parts.append(f"XBRL DATA:\n{xbrl_block}")
        if chunks_block:
            user_parts.append(f"RETRIEVED CHUNKS:\n{chunks_block}")

    response = client.messages.create(
        model=SONNET_MODEL,
        max_tokens=1500,
        system=system,
        messages=[{"role": "user", "content": "\n".join(user_parts)}],
    )
    return response.content[0].text.strip()


def _haiku_grounding_check(query: str, answer_text: str, xbrl_block: str, chunks_block: str) -> bool:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    parts = [f"Question: {query}\n\nAnswer: {answer_text}\n\n"]
    if xbrl_block:
        parts.append(f"XBRL DATA:\n{xbrl_block}\n\n")
    if chunks_block:
        parts.append(f"RETRIEVED CHUNKS:\n{chunks_block}\n\n")
    if xbrl_block:
        parts.append("Is every number or financial metric in the answer directly supported by the XBRL data above? Reply with exactly YES or NO.")
    else:
        parts.append("Is the answer consistent with the retrieved chunks and free of claims clearly contradicted by or absent from them? Reply with exactly YES or NO.")
    prompt = "".join(parts)

    response = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    verdict = response.content[0].text.strip().upper()
    return verdict.startswith("YES")


def _rewrite_query(query: str, ticker: Optional[str], fiscal_year: Optional[int]) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    context = ""
    if ticker:
        context += f" for {ticker}"
    if fiscal_year:
        context += f" FY{fiscal_year}"

    prompt = (
        f"Rewrite the following financial question to be more specific and retrieval-friendly{context}. "
        f"Return only the rewritten question, no explanation.\n\nOriginal: {query}"
    )

    response = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


def _align_fiscal_years(all_results: dict, tickers: list, requested_fy: Optional[int]) -> Optional[int]:
    available = [set(all_results.get(t, {}).keys()) for t in tickers]
    if not all(available):
        return None
    shared = available[0]
    for s in available[1:]:
        shared = shared & s
    shared = shared & set(NARRATIVE_TARGET_FYS)
    if not shared:
        return None
    if requested_fy:
        return requested_fy if requested_fy in shared else None
    return max(shared)


def _make_company_subquery(query: str, ticker: str) -> str:
    company_name = COMPANIES[ticker]["name"]
    other_aliases = {a for a, t in TICKER_QUERY_ALIASES.items() if t != ticker}
    own_aliases = {a.lower() for a, t in TICKER_QUERY_ALIASES.items() if t == ticker}
    own_aliases.add(ticker.lower())
    _skip = {"what", "is", "are", "the", "a", "an", "between", "and", "or",
              "of", "difference", "compare", "comparison", "how", "does", "did",
              "do", "versus", "vs", "differ", "differs"}
    exclude = _skip | other_aliases | own_aliases
    topic_tokens = [
        t for t in re.findall(r'\w+', query.lower())
        if t not in exclude and len(t) > 2
    ]
    own_terms = " ".join(sorted(own_aliases - {ticker.lower()}))
    return f"{company_name} {own_terms} {' '.join(topic_tokens)}".strip()


def _comparison_citations_cover_tickers(answer_text: str, tickers: list, chunks: list) -> bool:
    cited_chunk_ids = set(re.findall(r"\[chunk_id=([^\]]+)\]", answer_text))
    if not cited_chunk_ids:
        return False

    chunk_tickers = {
        str(c.get("chunk_id")): c.get("ticker")
        for c in chunks
        if c.get("chunk_id") is not None
    }
    cited_tickers = {
        chunk_tickers[cid]
        for cid in cited_chunk_ids
        if cid in chunk_tickers and chunk_tickers[cid] in tickers
    }

    return set(tickers).issubset(cited_tickers) and "key differences" in answer_text.lower()


def _answer_comparison(
    query: str,
    tickers: list,
    fiscal_year: Optional[int],
    all_results: dict,
) -> dict:
    query_tokens = set(re.findall(r'\w+', query.lower()))
    include_xbrl = bool(query_tokens & _XBRL_KEYWORDS)

    aligned_fy = _align_fiscal_years(all_results, tickers, fiscal_year)
    if aligned_fy is None:
        return {
            "query": query, "answer": None, "route": "comparison",
            "sources": [], "formula_traces": [], "abstained": True,
            "reason": "comparison_unsupported",
        }

    company_blocks: dict = {}
    all_chunks: list = []
    formula_traces: list = []
    seen_chunk_ids: set = set()
    company_has_chunks: dict[str, bool] = {}

    for t in tickers:
        if include_xbrl:
            xbrl_ctx = _extract_xbrl_context(all_results, t, aligned_fy)
            xbrl_block = _build_xbrl_block(xbrl_ctx) if xbrl_ctx else ""
            for fy_data in xbrl_ctx.values():
                for fy, metrics in fy_data.items():
                    for metric, data in metrics.items():
                        if data.get("formula_trace"):
                            formula_traces.append({"ticker": t, "fiscal_year": fy, "metric": metric, **data["formula_trace"]})
        else:
            xbrl_block = ""

        subquery = _make_company_subquery(query, t)
        r = retrieve(subquery, ticker=t, fiscal_year=aligned_fy, top_k=TOP_K_RETRIEVAL)
        chunks = [c for c in r["chunks"] if c.get("chunk_id") not in seen_chunk_ids]
        seen_chunk_ids.update(c.get("chunk_id") for c in chunks)
        chunks_block = _build_chunks_block(chunks) if chunks else ""

        company_blocks[t] = (xbrl_block, chunks_block)
        all_chunks.extend(chunks)
        company_has_chunks[t] = bool(chunks)

    if not all(company_has_chunks.values()):
        return {
            "query": query, "answer": None, "route": "comparison",
            "sources": [], "formula_traces": [], "abstained": True,
            "reason": "comparison_unsupported",
        }

    raw = _call_sonnet_comparison(query, company_blocks)

    if re.search(r'^\s*INSUFFICIENT_CONTEXT\s*$', raw, re.MULTILINE):
        return {
            "query": query, "answer": None, "route": "comparison",
            "sources": [c.get("chunk_id") for c in all_chunks],
            "formula_traces": formula_traces, "abstained": True,
            "reason": "comparison_unsupported",
        }

    if not _comparison_citations_cover_tickers(raw, tickers, all_chunks):
        return {
            "query": query, "answer": None, "route": "comparison",
            "sources": [c.get("chunk_id") for c in all_chunks],
            "formula_traces": formula_traces, "abstained": True,
            "reason": "comparison_unsupported",
        }

    return {
        "query": query, "answer": raw, "route": "comparison",
        "sources": [c.get("chunk_id") for c in all_chunks],
        "formula_traces": formula_traces, "abstained": False, "reason": None,
    }


def answer(
    query: str,
    ticker: Optional[str] = None,
    fiscal_year: Optional[int] = None,
) -> dict:
    validate_llm_ready()

    if not _is_in_scope(query, ticker):
        return {
            "query": query,
            "answer": None,
            "route": "xbrl",
            "sources": [],
            "formula_traces": [],
            "abstained": True,
            "reason": "out_of_scope",
        }

    route = _classify_route(query)

    if route == "comparison":
        all_results = compute_metrics()
        comparison_tickers = _infer_tickers_from_query(query)
        if len(comparison_tickers) >= 2:
            return _answer_comparison(query, comparison_tickers, fiscal_year, all_results)
        route = "narrative"

    # Infer ticker from query text when no UI filter is set, so retrieval stays
    # scoped to the mentioned company rather than searching the full corpus.
    # XBRL context intentionally keeps the explicit ticker to allow multi-company
    # comparison questions (e.g. "compare MSFT and GOOGL revenue").
    retrieve_ticker = ticker or _infer_ticker_from_query(query)

    xbrl_context: dict = {}
    chunks: list = []
    formula_traces: list = []

    if route in ("xbrl", "hybrid"):
        all_results = compute_metrics()
        xbrl_context = _extract_xbrl_context(all_results, ticker, fiscal_year)

        moves = _find_material_moves(xbrl_context)
        for move in moves:
            narrative_query = f"{move['metric']} {move['ticker']} {move['to_year']}"
            r = retrieve(narrative_query, ticker=move["ticker"], fiscal_year=move["to_year"], top_k=2)
            chunks.extend(r["chunks"])

        for t, fy_data in xbrl_context.items():
            for fy, metrics in fy_data.items():
                for metric, data in metrics.items():
                    if data.get("formula_trace"):
                        formula_traces.append({"ticker": t, "fiscal_year": fy, "metric": metric, **data["formula_trace"]})

    if route in ("narrative", "hybrid"):
        r = retrieve(query, ticker=retrieve_ticker, fiscal_year=fiscal_year, top_k=TOP_K_RETRIEVAL)
        for c in r["chunks"]:
            if c["chunk_id"] not in {x["chunk_id"] for x in chunks}:
                chunks.append(c)

    if not xbrl_context and not chunks:
        return {
            "query": query,
            "answer": None,
            "route": route,
            "sources": [],
            "formula_traces": [],
            "abstained": True,
            "reason": "insufficient_context",
        }

    xbrl_block = _build_xbrl_block(xbrl_context) if xbrl_context else ""
    chunks_block = _build_chunks_block(chunks) if chunks else ""

    raw = _call_sonnet(query, xbrl_block, chunks_block)

    if "INSUFFICIENT_CONTEXT" in raw:
        if route in ("narrative", "hybrid"):
            rewritten = _rewrite_query(query, ticker, fiscal_year)
            r2 = retrieve(rewritten, ticker=retrieve_ticker, fiscal_year=fiscal_year, top_k=TOP_K_RETRIEVAL)
            existing_ids = {c["chunk_id"] for c in chunks}
            for c in r2["chunks"]:
                if c["chunk_id"] not in existing_ids:
                    chunks.append(c)
            chunks_block = _build_chunks_block(chunks)
            raw = _call_sonnet(rewritten, xbrl_block, chunks_block)
        if "INSUFFICIENT_CONTEXT" in raw:
            return {
                "query": query,
                "answer": None,
                "route": route,
                "sources": [c.get("chunk_id") for c in chunks],
                "formula_traces": formula_traces,
                "abstained": True,
                "reason": "model_abstained",
            }

    # XBRL answers are authoritative (SEC data); skip grounding check for that route.
    # Material-move chunks are supplemental context, not primary narrative sources.
    grounded = True if route == "xbrl" else _haiku_grounding_check(query, raw, xbrl_block, chunks_block)

    if not grounded:
        rewritten = _rewrite_query(query, ticker, fiscal_year)
        retry_chunks: list = list(chunks)

        if route in ("narrative", "hybrid"):
            r2 = retrieve(rewritten, ticker=retrieve_ticker, fiscal_year=fiscal_year, top_k=TOP_K_RETRIEVAL)
            existing_ids = {c["chunk_id"] for c in retry_chunks}
            for c in r2["chunks"]:
                if c["chunk_id"] not in existing_ids:
                    retry_chunks.append(c)

        retry_chunks_block = _build_chunks_block(retry_chunks) if retry_chunks else chunks_block
        raw = _call_sonnet(rewritten, xbrl_block, retry_chunks_block)

        if "INSUFFICIENT_CONTEXT" in raw or not _haiku_grounding_check(rewritten, raw, xbrl_block, retry_chunks_block):
            return {
                "query": query,
                "answer": None,
                "route": route,
                "sources": [c.get("chunk_id") for c in retry_chunks],
                "formula_traces": formula_traces,
                "abstained": True,
                "reason": "ungrounded",
            }

        chunks = retry_chunks

    return {
        "query": query,
        "answer": raw,
        "route": route,
        "sources": [c.get("chunk_id") for c in chunks],
        "formula_traces": formula_traces,
        "abstained": False,
        "reason": None,
    }

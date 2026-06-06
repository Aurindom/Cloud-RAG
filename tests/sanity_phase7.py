"""Phase 7 sanity test — eval framework structure and routing. No API calls."""
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"

errors = []


def check(label, condition, fatal=True):
    if condition:
        print(f"{PASS} {label}")
    else:
        marker = FAIL if fatal else WARN
        print(f"{marker} {label}")
        if fatal:
            errors.append(label)


print("\n=== Phase 7 Sanity Test ===\n")

# 1. Imports
try:
    from evaluation.eval import (
        _auto_generate_questions,
        _load_narrative_questions,
        _score_grounding,
        _score_hallucination,
        _score_route,
        run_eval,
    )
    from metrics.compute import compute_metrics
    check("evaluation.eval imports without error", True)
except Exception as exc:
    check(f"evaluation.eval imports without error ({exc})", False)
    sys.exit(1)

# 2. Narrative questions YAML loads
try:
    nq = _load_narrative_questions()
    check("narrative_questions.yaml loads", True)
except Exception as exc:
    check(f"narrative_questions.yaml loads ({exc})", False)
    sys.exit(1)

check("narrative questions is a list", isinstance(nq, list))
check("at least 5 hand-written questions", len(nq) >= 5)
for q in nq:
    required = {"id", "question", "expected_route", "should_abstain", "category"}
    check(f"narrative question '{q.get('id')}' has required fields", required.issubset(q.keys()))

# 3. Auto-generation
results = compute_metrics()
auto_qs = _auto_generate_questions(results)
check("auto-generation returns a list", isinstance(auto_qs, list))
check("auto-generated questions > 10", len(auto_qs) > 10)

from config import COMPANIES, NARRATIVE_TARGET_FYS
expected_min = len(COMPANIES) * len(NARRATIVE_TARGET_FYS)
check(f"auto-generated >= {expected_min} questions", len(auto_qs) >= expected_min)

for q in auto_qs[:5]:
    required = {"id", "question", "expected_route", "ticker", "fiscal_year", "key_metric", "expected_value", "category"}
    check(f"auto-question '{q.get('id')}' has required fields", required.issubset(q.keys()))
    check(f"auto-question '{q.get('id')}' expected_value is not None", q["expected_value"] is not None)

# 4. Route scoring
check("route 'xbrl' matches 'xbrl'", _score_route({"expected_route": "xbrl"}, "xbrl") is True)
check("route 'narrative' vs 'xbrl' is False", _score_route({"expected_route": "narrative"}, "xbrl") is False)

# 5. Grounding rate
check("grounding rate on None answer is 0.0", _score_grounding(None) == 0.0)
check(
    "grounding rate counts citation sentences",
    _score_grounding("Revenue was $245B [concept=Revenues, accession=123]. Growth accelerated.") > 0,
)
check(
    "grounding rate on fully cited answer is 1.0",
    _score_grounding("Revenue grew [concept=Revenues]. Margin improved [chunk_id=abc].") == 1.0,
)

# 6. Hallucination check - percentage metrics
halluc = _score_hallucination("Gross margin was 69.8%.", 0.6976, "gross_margin")
check("hallucination check: correct pct not flagged", halluc is False)
halluc_wrong = _score_hallucination("Gross margin was 50.0%.", 0.6976, "gross_margin")
check("hallucination check: wrong pct flagged as True", halluc_wrong is True)
halluc_none = _score_hallucination("No numbers here.", 0.6976, "gross_margin")
check("hallucination check: no number in answer returns None", halluc_none is None)

# 7. Dry run produces correct structure
output = run_eval(dry_run=True)
check("run_eval dry_run returns dict", isinstance(output, dict))
check("output has 'summary' key", "summary" in output)
check("output has 'questions' key", "questions" in output)

s = output["summary"]
check("summary has total_questions", "total_questions" in s)
check("summary has route_accuracy", "route_accuracy" in s)
check("summary has auto_generated count", "auto_generated" in s)
check("summary has hand_written count", "hand_written" in s)
check("summary has hallucination_count", "hallucination_count" in s)
check("total_questions = auto + hand_written", s["total_questions"] == s["auto_generated"] + s["hand_written"])
check("route_accuracy between 0 and 1", 0.0 <= s["route_accuracy"] <= 1.0)
check("dry_run flag is True in summary", s["dry_run"] is True)

# 8. Results written to disk
from config import XBRL_FACTS_PATH
results_path = XBRL_FACTS_PATH.parent / "eval_results.json"
check("eval_results.json written to data/", results_path.exists())
if results_path.exists():
    with open(results_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    check("saved JSON has summary key", "summary" in saved)

# 9. No hardcoded dollar amounts in eval.py
src = (BASE_DIR / "evaluation" / "eval.py").read_text(encoding="utf-8")
check("No hardcoded dollar amounts in eval.py", "245_122" not in src and "211_915" not in src)
check("No hardcoded expected values in eval.py", "0.6976" not in src and "0.4464" not in src)
check("Route classification used from synthesis.engine", "_classify_route" in src)

# 10. Categories in summary
check("categories dict present in summary", "categories" in s)
check("factual_xbrl category present", "factual_xbrl" in s.get("categories", {}))
check("yoy_comparison category present", "yoy_comparison" in s.get("categories", {}))

print(f"\n{'='*35}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED - fix before Phase 8.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 7 complete.")

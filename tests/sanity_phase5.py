"""Phase 5 sanity test — routing, linkage, abstain. No API calls."""
import sys
from pathlib import Path
from unittest.mock import patch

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


print("\n=== Phase 5 Sanity Test ===\n")

# 1. Module imports
try:
    from synthesis.engine import (
        _classify_route,
        _find_material_moves,
        _extract_xbrl_context,
        _infer_tickers_from_query,
        _align_fiscal_years,
        _make_company_subquery,
        answer,
    )
    check("synthesis.engine imports without error", True)
except Exception as exc:
    check(f"synthesis.engine imports without error ({exc})", False)
    sys.exit(1)

# 2. Query router
check("'what was revenue' routes to xbrl", _classify_route("what was revenue in 2024") == "xbrl")
check("'why did margins improve' routes to narrative", _classify_route("why did margins improve") == "narrative")
check("'how did revenue growth explain' routes to hybrid", _classify_route("how did revenue growth explain margins") == "hybrid")
check("'what is fcf' routes to xbrl", _classify_route("what is fcf") == "xbrl")
check("'explain strategy' routes to narrative", _classify_route("explain the strategy") == "narrative")
check("'why did earnings ratio trend' routes to hybrid", _classify_route("why did earnings ratio trend lower") == "hybrid")
comparison_question = "What is difference between Microsoft's cloud strategy and Amazon's"
check("'MSFT vs AMZN strategy' routes to comparison", _classify_route(comparison_question) == "comparison")
check("comparison ticker inference finds both companies", set(_infer_tickers_from_query(comparison_question)) == {"MSFT", "AMZN"})

# 3. Material moves detection
from metrics.compute import compute_metrics
from config import CAGR_END_YEAR, CAGR_START_YEAR, COMPANIES

all_results = compute_metrics()
sample_ticker = list(COMPANIES.keys())[0]
sample_xbrl = {sample_ticker: all_results[sample_ticker]}
moves = _find_material_moves(sample_xbrl)
check("_find_material_moves returns a list", isinstance(moves, list))
if moves:
    m = moves[0]
    check("move has required keys", {"ticker", "metric", "from_year", "to_year", "delta_pct"}.issubset(m.keys()))
    check("move delta_pct >= 10.0", m["delta_pct"] >= 10.0)

# 4. XBRL context extraction - ticker filter
xbrl_context = _extract_xbrl_context(all_results, ticker="MSFT", fiscal_year=None)
check("XBRL context ticker filter returns only MSFT", set(xbrl_context.keys()) == {"MSFT"})

# 5. XBRL context extraction - fiscal year filter
from config import NARRATIVE_TARGET_FYS
xbrl_context_fy = _extract_xbrl_context(all_results, ticker=None, fiscal_year=CAGR_END_YEAR)
for ticker in COMPANIES:
    if ticker in xbrl_context_fy:
        check(
            f"{ticker} context has only FY{CAGR_END_YEAR}",
            set(xbrl_context_fy[ticker].keys()) == {CAGR_END_YEAR},
        )

aligned_year = _align_fiscal_years(all_results, ["MSFT", "AMZN"], None)
check("comparison aligns to latest narrative year", aligned_year == max(NARRATIVE_TARGET_FYS))
check("comparison accepts shared requested narrative year", _align_fiscal_years(all_results, ["MSFT", "AMZN"], max(NARRATIVE_TARGET_FYS)) == max(NARRATIVE_TARGET_FYS))
check("comparison rejects non-narrative requested year", _align_fiscal_years(all_results, ["MSFT", "AMZN"], 2021) is None)
check("MSFT comparison subquery stays company-specific", "Microsoft" in _make_company_subquery(comparison_question, "MSFT"))
check("AMZN comparison subquery includes AWS alias", "aws" in _make_company_subquery(comparison_question, "AMZN").lower())

# 6. Abstain path - answer() with no API key raises EnvironmentError
import os
env_backup = os.environ.pop("ANTHROPIC_API_KEY", None)

try:
    import synthesis.engine as eng
    import config as _cfg
    orig_eng_key = eng.ANTHROPIC_API_KEY
    orig_cfg_key = _cfg.ANTHROPIC_API_KEY
    eng.ANTHROPIC_API_KEY = ""
    _cfg.ANTHROPIC_API_KEY = ""
    raised = False
    try:
        answer("what was MSFT revenue", ticker="MSFT")
    except EnvironmentError:
        raised = True
    check("answer() raises EnvironmentError when API key missing", raised)
    eng.ANTHROPIC_API_KEY = orig_eng_key
    _cfg.ANTHROPIC_API_KEY = orig_cfg_key
finally:
    if env_backup:
        os.environ["ANTHROPIC_API_KEY"] = env_backup

# 7. answer() with mocked Sonnet returns correct structure
MOCK_ANSWER = "MSFT FY2024 revenue was $245B [concept=Revenues, accession=0000789019-24-000095]"

with patch("synthesis.engine.validate_llm_ready", return_value=None), \
     patch("synthesis.engine._call_sonnet", return_value=MOCK_ANSWER), \
     patch("synthesis.engine._haiku_grounding_check", return_value=True):
    result = answer("what was MSFT revenue in 2024", ticker="MSFT", fiscal_year=2024)

check("mocked answer returns dict", isinstance(result, dict))
required_keys = {"query", "answer", "route", "sources", "formula_traces", "abstained", "reason"}
check("answer has all required keys", required_keys.issubset(result.keys()))
check("answer is not abstained", result["abstained"] is False)
check("answer text is non-empty", bool(result["answer"]))
check("route is xbrl (revenue query)", result["route"] == "xbrl")
check("formula_traces is a list", isinstance(result["formula_traces"], list))
check("sources is a list", isinstance(result["sources"], list))

# 7b. grounding check failure triggers abstain (narrative route — XBRL-only skips the check)
MOCK_CHUNK = {"chunk_id": "MSFT_2024_k_0", "text": "test chunk", "ticker": "MSFT", "fiscal_year": 2024}
with patch("synthesis.engine.validate_llm_ready", return_value=None), \
     patch("synthesis.engine._call_sonnet", return_value=MOCK_ANSWER), \
     patch("synthesis.engine._haiku_grounding_check", return_value=False), \
     patch("synthesis.engine._rewrite_query", return_value="MSFT margins 2024"), \
     patch("synthesis.engine.retrieve", return_value={"chunks": [MOCK_CHUNK]}):
    ungrounded_result = answer("why did MSFT margins improve in 2024", ticker="MSFT", fiscal_year=2024)

check("failed grounding check triggers abstain", ungrounded_result["abstained"] is True)
check("ungrounded abstain reason is ungrounded", ungrounded_result["reason"] == "ungrounded")

# 8. Abstain triggers when Sonnet returns INSUFFICIENT_CONTEXT
with patch("synthesis.engine.validate_llm_ready", return_value=None), \
     patch("synthesis.engine._call_sonnet", return_value="INSUFFICIENT_CONTEXT"):
    abstain_result = answer("what was revenue", ticker="MSFT", fiscal_year=2024)

check("INSUFFICIENT_CONTEXT triggers abstain", abstain_result["abstained"] is True)
check("abstain reason is model_abstained", abstain_result["reason"] == "model_abstained")
check("abstain answer is None", abstain_result["answer"] is None)

# 8b. Comparison route accepts cited evidence for both companies
def _mock_retrieve(query, ticker=None, fiscal_year=None, top_k=None):
    return {
        "chunks": [{
            "chunk_id": f"{ticker}_{fiscal_year}_k_0",
            "text": f"{ticker} cloud strategy evidence",
            "ticker": ticker,
            "fiscal_year": fiscal_year,
            "accession_number": "0000000000-24-000001",
        }]
    }


MOCK_COMPARISON = (
    "Microsoft: cloud strategy evidence [chunk_id=MSFT_2024_k_0]\n"
    "Amazon: cloud strategy evidence [chunk_id=AMZN_2024_k_0]\n"
    "Key differences: Microsoft and Amazon differ in focus [chunk_id=MSFT_2024_k_0] [chunk_id=AMZN_2024_k_0]"
)

with patch("synthesis.engine.validate_llm_ready", return_value=None), \
     patch("synthesis.engine.retrieve", side_effect=_mock_retrieve), \
     patch("synthesis.engine._call_sonnet_comparison", return_value=MOCK_COMPARISON):
    comparison_result = answer(comparison_question, ticker=None, fiscal_year=2024)

check("comparison answer does not abstain when both sides are cited", comparison_result["abstained"] is False)
check("comparison answer route is comparison", comparison_result["route"] == "comparison")
check("comparison answer returns both source chunks", set(comparison_result["sources"]) == {"MSFT_2024_k_0", "AMZN_2024_k_0"})

# 9. No hardcoded values in engine.py
src = (BASE_DIR / "synthesis" / "engine.py").read_text(encoding="utf-8")
# Tickers must not appear in routing/logic strings; alias maps live in companies.yaml via config
check("No hardcoded ticker in routing logic", 'ticker == "MSFT"' not in src and 'ticker == "AMZN"' not in src)
check("Ticker aliases loaded from config (not hardcoded)", "TICKER_QUERY_ALIASES" in src and "_TICKER_QUERY_ALIASES" not in src)
check("No hardcoded model name in engine.py", "claude-sonnet" not in src and "claude-haiku" not in src)
check("MATERIAL_DELTA_THRESHOLD used from config", "MATERIAL_DELTA_THRESHOLD" in src)

print(f"\n{'='*35}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED - fix before Phase 6.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 5 complete.")

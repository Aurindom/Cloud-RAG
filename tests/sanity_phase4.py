"""Phase 4 sanity test: hybrid retrieval pipeline."""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import COMPANIES, NARRATIVE_TARGET_FYS, TOP_K_RETRIEVAL
from retrieval.pipeline import retrieve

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


print("\n=== Phase 4 Sanity Test ===\n")

# 1. Smoke query - unfiltered
try:
    result = retrieve("revenue growth cloud segment")
    check("retrieve() returns without error", True)
except Exception as exc:
    check(f"retrieve() returns without error ({exc})", False)
    sys.exit(1)

# 2. Return structure
check("result has 'query' key", "query" in result)
check("result has 'chunks' key", "chunks" in result)
check("result has 'rrf_scores' key", "rrf_scores" in result)
check("result has 'filters' key", "filters" in result)

# 3. Chunk count
check(
    f"returns top_k={TOP_K_RETRIEVAL} chunks",
    len(result["chunks"]) == TOP_K_RETRIEVAL,
)
check(
    "rrf_scores length matches chunks length",
    len(result["rrf_scores"]) == len(result["chunks"]),
)

# 4. Chunk fields
required_fields = {"text", "ticker", "fiscal_year", "chunk_index", "chunk_id", "accession_number"}
for i, chunk in enumerate(result["chunks"]):
    missing = required_fields - set(chunk.keys())
    check(f"chunk[{i}] has all required fields", not missing)

# 5. RRF scores are descending
scores = result["rrf_scores"]
check(
    "rrf_scores are in descending order",
    all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
)

# 6. Ticker filter
for ticker in COMPANIES:
    r = retrieve("operating income margin", ticker=ticker)
    all_match = all(c["ticker"] == ticker for c in r["chunks"])
    check(f"ticker filter '{ticker}' returns only that ticker", all_match)

# 7. Fiscal year filter
for fy in NARRATIVE_TARGET_FYS:
    r = retrieve("revenue growth", fiscal_year=fy)
    all_match = all(c["fiscal_year"] == fy for c in r["chunks"])
    check(f"fiscal_year filter {fy} returns only that year", all_match)

# 8. Combined filter
r = retrieve("capital expenditure investments", ticker="AMZN", fiscal_year=2024)
check("combined filter AMZN+2024: chunks present", len(r["chunks"]) > 0)
if r["chunks"]:
    check(
        "combined filter AMZN+2024: all chunks match",
        all(c["ticker"] == "AMZN" and c["fiscal_year"] == 2024 for c in r["chunks"]),
    )

# 9. Empty filter returns empty gracefully
r_empty = retrieve("cloud revenue", ticker="MSFT", fiscal_year=1990)
check("nonexistent filter returns empty chunks list (not error)", r_empty["chunks"] == [])

# 10. BM25 keyword relevance - exact term should rank high
r_kw = retrieve("AWS operating income 2024", ticker="AMZN", fiscal_year=2024)
combined_text = " ".join(c["text"].lower() for c in r_kw["chunks"])
check(
    "keyword query 'AWS' appears in at least one returned chunk",
    "aws" in combined_text,
    fatal=False,
)

# 11. No hardcoded values in pipeline.py
src = (BASE_DIR / "retrieval" / "pipeline.py").read_text(encoding="utf-8")
check("No hardcoded ticker strings in pipeline.py", '"MSFT"' not in src and '"AMZN"' not in src and '"GOOGL"' not in src)
check("No hardcoded top_k int in pipeline.py", "top_k = 5" not in src)
check("RRF_K constant present", "_RRF_K" in src)

# 12. AMZN CapEx alias fix - verify concept in settings
from config import XBRL_CONCEPT_ALIASES
capex_aliases = XBRL_CONCEPT_ALIASES.get("capex", [])
check(
    "AMZN CapEx alias 'PaymentsForCapitalExpenditures' in settings",
    "PaymentsForCapitalExpenditures" in capex_aliases,
)

print(f"\n{'='*35}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED - fix before Phase 5.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 4 complete.")

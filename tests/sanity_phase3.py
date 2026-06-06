"""Phase 3 sanity test — verifies metrics compute module."""
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import (
    CAGR_END_YEAR,
    CAGR_START_YEAR,
    COMPANIES,
    XBRL_CONCEPT_ALIASES,
    XBRL_FACTS_PATH,
)
from metrics.compute import compute_metrics, get_comparison_table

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


def get_raw(df, ticker, fy, alias_key):
    aliases = XBRL_CONCEPT_ALIASES.get(alias_key, [])
    sub = df[(df["ticker"] == ticker) & (df["fiscal_year"] == fy)]
    for concept in aliases:
        row = sub[sub["concept"] == concept]
        if not row.empty:
            return float(row.iloc[0]["value"])
    return None


print("\n=== Phase 3 Sanity Test ===\n")

# 1. Module imports and compute runs
try:
    df_raw = pd.read_parquet(XBRL_FACTS_PATH)
    results = compute_metrics(df_raw)
    check("compute_metrics() runs without error", True)
except Exception as exc:
    check(f"compute_metrics() runs without error ({exc})", False)
    sys.exit(1)

# 2. Output structure: all companies present
for ticker in COMPANIES:
    check(f"Results contain ticker: {ticker}", ticker in results)

# 3. All 7 base metrics + CAGR present for each company at CAGR_END_YEAR
BASE_METRICS = [
    "revenue", "revenue_yoy_growth", "gross_margin",
    "operating_margin", "net_margin", "de_ratio", "fcf",
]
for ticker in COMPANIES:
    fy_data = results[ticker]
    check(f"{ticker}: CAGR_END_YEAR ({CAGR_END_YEAR}) present", CAGR_END_YEAR in fy_data)
    if CAGR_END_YEAR in fy_data:
        for metric in BASE_METRICS:
            check(f"{ticker} FY{CAGR_END_YEAR}: metric present '{metric}'", metric in fy_data[CAGR_END_YEAR])
        check(f"{ticker} FY{CAGR_END_YEAR}: revenue_cagr present", "revenue_cagr" in fy_data[CAGR_END_YEAR])

# 4. formula_trace keys present on every metric
for ticker in COMPANIES:
    if CAGR_END_YEAR not in results[ticker]:
        continue
    m = results[ticker][CAGR_END_YEAR]
    for metric in BASE_METRICS:
        if metric in m:
            check(
                f"{ticker} FY{CAGR_END_YEAR} {metric}: has formula_trace",
                "formula_trace" in m[metric] and "formula" in m[metric]["formula_trace"],
            )

# 5. Formula correctness: verify computed margins match raw XBRL arithmetic
for ticker in COMPANIES:
    if CAGR_END_YEAR not in results[ticker]:
        continue
    raw_rev = get_raw(df_raw, ticker, CAGR_END_YEAR, "revenue")
    raw_gp = get_raw(df_raw, ticker, CAGR_END_YEAR, "gross_profit")
    raw_oi = get_raw(df_raw, ticker, CAGR_END_YEAR, "operating_income")
    raw_ni = get_raw(df_raw, ticker, CAGR_END_YEAR, "net_income")
    m = results[ticker][CAGR_END_YEAR]

    if raw_gp and raw_rev:
        expected_gm = raw_gp / raw_rev
        actual_gm = m["gross_margin"]["value"]
        check(
            f"{ticker} FY{CAGR_END_YEAR} gross_margin formula correct "
            f"(expected {expected_gm*100:.2f}%, got {actual_gm*100:.2f}%)" if actual_gm else
            f"{ticker} FY{CAGR_END_YEAR} gross_margin formula correct (got None)",
            actual_gm is not None and abs(actual_gm - expected_gm) < 1e-9,
        )
    if raw_oi and raw_rev:
        expected_om = raw_oi / raw_rev
        actual_om = m["operating_margin"]["value"]
        check(
            f"{ticker} FY{CAGR_END_YEAR} operating_margin formula correct "
            f"(expected {expected_om*100:.2f}%, got {actual_om*100:.2f}%)" if actual_om else
            f"{ticker} FY{CAGR_END_YEAR} operating_margin formula correct (got None)",
            actual_om is not None and abs(actual_om - expected_om) < 1e-9,
        )
    if raw_ni and raw_rev:
        expected_nm = raw_ni / raw_rev
        actual_nm = m["net_margin"]["value"]
        check(
            f"{ticker} FY{CAGR_END_YEAR} net_margin formula correct "
            f"(expected {expected_nm*100:.2f}%, got {actual_nm*100:.2f}%)" if actual_nm else
            f"{ticker} FY{CAGR_END_YEAR} net_margin formula correct (got None)",
            actual_nm is not None and abs(actual_nm - expected_nm) < 1e-9,
        )

# 6. MSFT FY2024 gross margin in known-good range (69-71%)
msft_gm = results.get("MSFT", {}).get(CAGR_END_YEAR, {}).get("gross_margin", {}).get("value")
check(
    f"MSFT FY{CAGR_END_YEAR} gross margin in 69-71% range (got {msft_gm*100:.2f}%)" if msft_gm else
    f"MSFT FY{CAGR_END_YEAR} gross margin in 69-71% range (got None)",
    msft_gm is not None and 0.69 <= msft_gm <= 0.71,
)

# 7. FCF positive for all companies at CAGR_END_YEAR
for ticker in COMPANIES:
    fcf = results.get(ticker, {}).get(CAGR_END_YEAR, {}).get("fcf", {}).get("value")
    check(
        f"{ticker} FY{CAGR_END_YEAR} FCF positive (${fcf/1e9:.1f}B)" if fcf else
        f"{ticker} FY{CAGR_END_YEAR} FCF positive (None)",
        fcf is not None and fcf > 0,
        fatal=False,
    )

# 8. YoY revenue growth positive for all at CAGR_END_YEAR (all three grew in 2024)
for ticker in COMPANIES:
    yoy = results.get(ticker, {}).get(CAGR_END_YEAR, {}).get("revenue_yoy_growth", {}).get("value")
    check(
        f"{ticker} FY{CAGR_END_YEAR} YoY growth positive ({yoy*100:.1f}%)" if yoy else
        f"{ticker} FY{CAGR_END_YEAR} YoY growth positive (None)",
        yoy is not None and yoy > 0,
    )

# 9. CAGR is positive and within 5-25% for all companies
for ticker in COMPANIES:
    cagr = results.get(ticker, {}).get(CAGR_END_YEAR, {}).get("revenue_cagr", {}).get("value")
    check(
        f"{ticker} CAGR ({CAGR_START_YEAR}-{CAGR_END_YEAR}) in 5-25% range ({cagr*100:.1f}%)" if cagr else
        f"{ticker} CAGR ({CAGR_START_YEAR}-{CAGR_END_YEAR}) in 5-25% range (None)",
        cagr is not None and 0.05 <= cagr <= 0.25,
    )

# 10. get_comparison_table returns a well-formed DataFrame
ct = get_comparison_table(results, "gross_margin")
check("get_comparison_table returns DataFrame", isinstance(ct, pd.DataFrame))
check("comparison table has required columns", {"ticker", "fiscal_year", "value"}.issubset(ct.columns))
check(f"comparison table has {len(COMPANIES) * 3} rows", len(ct) == len(COMPANIES) * 3)

# 11. No hardcoded values in compute.py
src = (BASE_DIR / "metrics" / "compute.py").read_text(encoding="utf-8")
check("No hardcoded dollar amounts in compute.py", "245_122" not in src and "171_009" not in src)
check("No hardcoded CIK in compute.py", "0000789019" not in src)

print(f"\n{'='*35}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED - fix before Phase 4.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 3 complete.")

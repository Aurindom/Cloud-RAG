"""Phase 1 sanity test — verifies XBRL ingestion output."""
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import COMPANIES, XBRL_CONCEPT_ALIASES, XBRL_FACTS_PATH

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


print("\n=== Phase 1 Sanity Test ===\n")

# 1. Parquet file exists and loads
try:
    df = pd.read_parquet(XBRL_FACTS_PATH)
    check("xbrl_facts.parquet exists and loads", True)
    check("Parquet has rows", len(df) > 0)
except Exception as e:
    check(f"xbrl_facts.parquet exists and loads ({e})", False)
    sys.exit(1)

# 2. Required columns present
required_cols = ["ticker", "company_name", "period_end", "fiscal_year",
                 "concept", "value", "unit", "accession_number",
                 "filed_date", "fiscal_mismatch"]
for col in required_cols:
    check(f"Column present: {col}", col in df.columns)

# 3. All companies present
for ticker in COMPANIES:
    check(f"Company present: {ticker}", ticker in df["ticker"].values)

# 4. Fiscal mismatch flags correct
msft_mismatch = df[df["ticker"] == "MSFT"]["fiscal_mismatch"].iloc[0]
amzn_mismatch = df[df["ticker"] == "AMZN"]["fiscal_mismatch"].iloc[0]
googl_mismatch = df[df["ticker"] == "GOOGL"]["fiscal_mismatch"].iloc[0]
check("MSFT fiscal_mismatch=True (June year-end)", msft_mismatch is True or msft_mismatch == True)
check("AMZN fiscal_mismatch=False (Dec year-end)", amzn_mismatch is False or amzn_mismatch == False)
check("GOOGL fiscal_mismatch=False (Dec year-end)", googl_mismatch is False or googl_mismatch == False)

# 5. fiscal_year derived from period_end (not EDGAR fy field)
msft_df = df[df["ticker"] == "MSFT"].copy()
msft_df["period_end"] = pd.to_datetime(msft_df["period_end"])
check(
    "MSFT fiscal_year matches period_end.year",
    (msft_df["fiscal_year"] == msft_df["period_end"].dt.year).all()
)

# 6. No duplicate (ticker, concept, period_end) rows
dupes = df.duplicated(subset=["ticker", "concept", "period_end"]).sum()
check(f"No duplicate (ticker, concept, period_end) rows (found {dupes})", dupes == 0)

# 7. Revenue spot-checks against known public figures (±2% tolerance)
revenue_concepts = set(XBRL_CONCEPT_ALIASES.get("revenue", []))
rev_df = df[df["concept"].isin(revenue_concepts)].copy()
rev_df["period_end"] = pd.to_datetime(rev_df["period_end"])

def get_revenue(ticker, year):
    rows = rev_df[
        (rev_df["ticker"] == ticker) &
        (rev_df["fiscal_year"] == year)
    ]
    return rows["value"].iloc[0] if not rows.empty else None

def within_pct(actual, expected, pct=0.02):
    if actual is None:
        return False
    return abs(actual - expected) / expected <= pct

KNOWN_REVENUES = {
    ("MSFT", 2024): 245_122_000_000,
    ("MSFT", 2023): 211_915_000_000,
    ("AMZN", 2024): 637_959_000_000,
    ("AMZN", 2023): 574_785_000_000,
    ("GOOGL", 2024): 350_018_000_000,
    ("GOOGL", 2023): 307_394_000_000,
}

for (ticker, year), expected in KNOWN_REVENUES.items():
    actual = get_revenue(ticker, year)
    check(
        f"Revenue spot-check {ticker} FY{year}: expected ${expected/1e9:.2f}B, "
        f"got ${actual/1e9:.2f}B" if actual else f"Revenue spot-check {ticker} FY{year}: NOT FOUND",
        within_pct(actual, expected)
    )

# 8. No null values in critical columns
for col in ["ticker", "concept", "value", "accession_number"]:
    null_count = df[col].isna().sum()
    check(f"No nulls in column: {col} (found {null_count})", null_count == 0)

# 9. Accession numbers are non-empty strings
empty_accn = (df["accession_number"] == "").sum()
check(f"All accession_numbers non-empty (found {empty_accn} empty)", empty_accn == 0,
      fatal=False)

# 10. Recent data present (FY2023 or later for all companies)
for ticker in COMPANIES:
    max_fy = df[df["ticker"] == ticker]["fiscal_year"].max()
    check(f"{ticker}: has FY2023+ data (max FY={max_fy})", max_fy >= 2023)

print(f"\n{'='*35}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED — fix before Phase 2.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 1 complete.")

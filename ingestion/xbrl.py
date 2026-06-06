import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    COMPANIES,
    DATA_DIR,
    EDGAR_COMPANY_FACTS_URL,
    EDGAR_HEADERS,
    EDGAR_RATE_LIMIT_DELAY,
    XBRL_CONCEPTS,
    XBRL_FACTS_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_ANNUAL_FORMS = {"10-K", "10-K/A"}


def fetch_company_facts(cik: str) -> dict:
    url = EDGAR_COMPANY_FACTS_URL.format(cik=cik)
    resp = requests.get(url, headers=EDGAR_HEADERS, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(
            f"EDGAR API returned {resp.status_code} for CIK {cik}. "
            f"Response: {resp.text[:300]}"
        )
    return resp.json()


def _extract_concept(
    facts: dict,
    concept: str,
    ticker: str,
    company_name: str,
    fiscal_year_end_month: int,
) -> list[dict]:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    concept_data = us_gaap.get(concept)
    if not concept_data:
        return []

    units = concept_data.get("units", {})
    unit_key = "USD" if "USD" in units else next(iter(units), None)
    if not unit_key:
        return []

    rows = []
    for entry in units[unit_key]:
        if entry.get("form") not in _ANNUAL_FORMS:
            continue

        period_end_str = entry.get("end")
        if not period_end_str:
            continue

        try:
            period_end = pd.to_datetime(period_end_str).date()
        except Exception:
            continue

        rows.append(
            {
                "ticker": ticker,
                "company_name": company_name,
                "period_end": period_end,
                "fiscal_year": period_end.year,
                "concept": concept,
                "value": entry.get("val"),
                "unit": unit_key,
                "accession_number": entry.get("accn", ""),
                "filed_date": entry.get("filed", ""),
                "fiscal_mismatch": (fiscal_year_end_month != 12),
            }
        )
    return rows


def _deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["filed_date"] = pd.to_datetime(df["filed_date"], errors="coerce")
    df = df.sort_values("filed_date", ascending=False)
    df = df.drop_duplicates(subset=["ticker", "concept", "period_end"], keep="first")
    return df.sort_values(["ticker", "concept", "period_end"]).reset_index(drop=True)


def ingest_company(ticker: str) -> pd.DataFrame:
    if ticker not in COMPANIES:
        raise ValueError(f"Ticker '{ticker}' not found in companies.yaml")

    info = COMPANIES[ticker]
    cik = info["cik"]
    company_name = info["name"]
    fiscal_year_end_month = info["fiscal_year_end_month"]

    logger.info(f"Fetching XBRL data: {ticker} (CIK {cik})")
    facts = fetch_company_facts(cik)

    all_rows = []
    found_concepts = []
    for concept in XBRL_CONCEPTS:
        rows = _extract_concept(facts, concept, ticker, company_name, fiscal_year_end_month)
        if rows:
            found_concepts.append(concept)
        all_rows.extend(rows)

    missing = [c for c in XBRL_CONCEPTS if c not in found_concepts]
    if missing:
        logger.warning(f"{ticker}: concepts not found in filing — {missing}")

    if not all_rows:
        logger.warning(f"{ticker}: no annual data extracted")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["ticker"] = ticker
    df = _deduplicate(df)
    logger.info(f"{ticker}: {len(df)} rows, {df['concept'].nunique()} concepts, "
                f"FY {sorted(df['fiscal_year'].dropna().astype(int).unique().tolist())}")
    return df


def print_summary(df: pd.DataFrame) -> None:
    from config import XBRL_CONCEPT_ALIASES

    print("\n=== XBRL Ingestion Summary ===")
    revenue_aliases = set(XBRL_CONCEPT_ALIASES.get("revenue", []))

    for ticker in sorted(df["ticker"].unique()):
        tdf = df[df["ticker"] == ticker]
        print(f"\n--- {ticker} ({tdf['company_name'].iloc[0]}) ---")
        print(f"  Rows: {len(tdf)}  |  Concepts: {tdf['concept'].nunique()}  |  "
              f"Fiscal mismatch: {tdf['fiscal_mismatch'].iloc[0]}")
        print(f"  Fiscal years: {sorted(tdf['fiscal_year'].dropna().astype(int).unique().tolist())}")

        rev = (
            tdf[tdf["concept"].isin(revenue_aliases)]
            .sort_values("period_end")
            .drop_duplicates(subset=["period_end"], keep="first")
        )
        if not rev.empty:
            print("  Revenue (USD billions):")
            for _, row in rev.tail(5).iterrows():
                print(f"    FY{int(row['fiscal_year'])} ({row['period_end']}): "
                      f"${row['value'] / 1e9:.2f}B  [accn: {row['accession_number']}]")


def run_ingestion(tickers: list[str] | None = None) -> pd.DataFrame:
    target = tickers or list(COMPANIES.keys())
    all_dfs = []

    for i, ticker in enumerate(target):
        df = ingest_company(ticker)
        if not df.empty:
            all_dfs.append(df)
        if i < len(target) - 1:
            time.sleep(EDGAR_RATE_LIMIT_DELAY)

    if not all_dfs:
        raise RuntimeError("No data ingested for any company.")

    combined = pd.concat(all_dfs, ignore_index=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(XBRL_FACTS_PATH, index=False)
    logger.info(f"Saved {len(combined)} rows → {XBRL_FACTS_PATH}")
    return combined


if __name__ == "__main__":
    tickers_arg = sys.argv[1:] or None
    df = run_ingestion(tickers_arg)
    print_summary(df)

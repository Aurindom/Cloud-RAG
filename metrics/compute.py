import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CAGR_END_YEAR,
    CAGR_START_YEAR,
    COMPANIES,
    XBRL_CONCEPT_ALIASES,
    XBRL_FACTS_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _resolve(df: pd.DataFrame, ticker: str, fiscal_year: int, alias_key: str) -> dict:
    aliases = XBRL_CONCEPT_ALIASES.get(alias_key, [])
    subset = df[(df["ticker"] == ticker) & (df["fiscal_year"] == fiscal_year)]
    for concept in aliases:
        row = subset[subset["concept"] == concept]
        if not row.empty:
            r = row.iloc[0]
            return {"value": float(r["value"]), "concept": concept, "accession": r["accession_number"]}
    return {"value": None, "concept": None, "accession": None, "missing_concept": alias_key}


def _div(num, den) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _yoy(current, prior) -> float | None:
    if current is None or prior is None or prior == 0:
        return None
    return (current - prior) / abs(prior)


def _cagr(start, end, years: int) -> float | None:
    if start is None or end is None or start <= 0 or end <= 0 or years <= 0:
        return None
    return (end / start) ** (1.0 / years) - 1


def compute_metrics(df: pd.DataFrame = None) -> dict:
    if df is None:
        df = pd.read_parquet(XBRL_FACTS_PATH)

    results: dict = {}

    for ticker in COMPANIES:
        results[ticker] = {}
        fiscal_years = sorted(
            df[df["ticker"] == ticker]["fiscal_year"].dropna().astype(int).unique().tolist()
        )

        for fy in fiscal_years:
            rev = _resolve(df, ticker, fy, "revenue")
            gp = _resolve(df, ticker, fy, "gross_profit")
            if gp["value"] is None:
                cor = _resolve(df, ticker, fy, "cost_of_revenue")
                if cor["value"] is not None and rev["value"] is not None:
                    gp = {
                        "value": rev["value"] - cor["value"],
                        "concept": f"derived({cor['concept']})",
                        "accession": cor["accession"],
                    }
            oi = _resolve(df, ticker, fy, "operating_income")
            ni = _resolve(df, ticker, fy, "net_income")
            ltd = _resolve(df, ticker, fy, "long_term_debt")
            se = _resolve(df, ticker, fy, "stockholders_equity")
            ocf = _resolve(df, ticker, fy, "operating_cash_flow")
            capex = _resolve(df, ticker, fy, "capex")
            prior_rev = _resolve(df, ticker, fy - 1, "revenue")

            fcf_val = None
            if ocf["value"] is not None and capex["value"] is not None:
                fcf_val = ocf["value"] - capex["value"]

            results[ticker][fy] = {
                "revenue": {
                    "value": rev["value"],
                    "formula_trace": {"formula": "XBRL direct", **rev},
                },
                "revenue_yoy_growth": {
                    "value": _yoy(rev["value"], prior_rev["value"]),
                    "formula_trace": {
                        "formula": "(revenue_t - revenue_t1) / abs(revenue_t1)",
                        "revenue_t": {**rev, "fiscal_year": fy},
                        "revenue_t1": {**prior_rev, "fiscal_year": fy - 1},
                    },
                },
                "gross_margin": {
                    "value": _div(gp["value"], rev["value"]),
                    "formula_trace": {"formula": "GrossProfit / Revenue", "gross_profit": gp, "revenue": rev},
                },
                "operating_margin": {
                    "value": _div(oi["value"], rev["value"]),
                    "formula_trace": {"formula": "OperatingIncome / Revenue", "operating_income": oi, "revenue": rev},
                },
                "net_margin": {
                    "value": _div(ni["value"], rev["value"]),
                    "formula_trace": {"formula": "NetIncome / Revenue", "net_income": ni, "revenue": rev},
                },
                "de_ratio": {
                    "value": _div(ltd["value"], se["value"]),
                    "formula_trace": {"formula": "LongTermDebt / StockholdersEquity", "long_term_debt": ltd, "stockholders_equity": se},
                },
                "fcf": {
                    "value": fcf_val,
                    "formula_trace": {"formula": "OperatingCashFlow - CapEx", "operating_cash_flow": ocf, "capex": capex},
                },
            }

        # 3-year CAGR anchored to CAGR_START_YEAR / CAGR_END_YEAR from settings.yaml
        if CAGR_END_YEAR in results[ticker] and CAGR_START_YEAR in results[ticker]:
            rev_start = _resolve(df, ticker, CAGR_START_YEAR, "revenue")
            rev_end = _resolve(df, ticker, CAGR_END_YEAR, "revenue")
            years = CAGR_END_YEAR - CAGR_START_YEAR
            results[ticker][CAGR_END_YEAR]["revenue_cagr"] = {
                "value": _cagr(rev_start["value"], rev_end["value"], years),
                "formula_trace": {
                    "formula": f"(revenue_{CAGR_END_YEAR} / revenue_{CAGR_START_YEAR})^(1/{years}) - 1",
                    f"revenue_{CAGR_END_YEAR}": rev_end,
                    f"revenue_{CAGR_START_YEAR}": rev_start,
                },
            }

    return results


def get_comparison_table(results: dict, metric: str, fiscal_years: list = None) -> pd.DataFrame:
    if fiscal_years is None:
        fiscal_years = [CAGR_START_YEAR, CAGR_END_YEAR - 1, CAGR_END_YEAR]
    rows = []
    for ticker, fy_data in results.items():
        for fy in fiscal_years:
            if fy in fy_data and metric in fy_data[fy]:
                rows.append({"ticker": ticker, "fiscal_year": fy, "value": fy_data[fy][metric]["value"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = compute_metrics()
    for ticker in results:
        print(f"\n--- {ticker} ---")
        for fy in sorted(results[ticker]):
            if fy < CAGR_START_YEAR:
                continue
            m = results[ticker][fy]
            rev = m["revenue"]["value"]
            yoy = m["revenue_yoy_growth"]["value"]
            cagr = m.get("revenue_cagr", {}).get("value")
            gm = m["gross_margin"]["value"]
            om = m["operating_margin"]["value"]
            nm = m["net_margin"]["value"]
            fcf = m["fcf"]["value"]
            de = m["de_ratio"]["value"]
            print(f"  FY{fy}:")
            if rev:  print(f"    Revenue:       ${rev/1e9:.2f}B")
            if yoy is not None:  print(f"    YoY Growth:    {yoy*100:.1f}%")
            if cagr is not None: print(f"    CAGR ({CAGR_START_YEAR}-{CAGR_END_YEAR}): {cagr*100:.1f}%")
            if gm is not None:   print(f"    Gross Margin:  {gm*100:.1f}%")
            if om is not None:   print(f"    Op Margin:     {om*100:.1f}%")
            if nm is not None:   print(f"    Net Margin:    {nm*100:.1f}%")
            if fcf is not None:  print(f"    FCF:           ${fcf/1e9:.2f}B")
            if de is not None:   print(f"    D/E Ratio:     {de:.2f}x")

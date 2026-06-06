import json

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cloud RAG — Financial Analysis",
    page_icon="📊",
    layout="wide",
)

from config import (
    ANTHROPIC_API_KEY,
    CAGR_END_YEAR,
    CAGR_START_YEAR,
    CHUNK_META_PATH,
    CHUNKS_PATH,
    COMPANIES,
    NARRATIVE_TARGET_FYS,
    XBRL_FACTS_PATH,
)
from metrics.compute import compute_metrics, get_comparison_table

_METRIC_LABELS = {
    "revenue": "Revenue",
    "revenue_yoy_growth": "YoY Growth",
    "gross_margin": "Gross Margin",
    "operating_margin": "Op Margin",
    "net_margin": "Net Margin",
    "de_ratio": "D/E Ratio",
    "fcf": "Free Cash Flow",
    "revenue_cagr": f"Revenue CAGR ({CAGR_START_YEAR}-{CAGR_END_YEAR})",
}

_PCT_METRICS = {"revenue_yoy_growth", "gross_margin", "operating_margin", "net_margin", "revenue_cagr"}
_DOLLAR_METRICS = {"revenue", "fcf"}
_RATIO_METRICS = {"de_ratio"}

_HIGHER_IS_BETTER = {"revenue", "revenue_yoy_growth", "gross_margin", "operating_margin", "net_margin", "fcf", "revenue_cagr"}
_LOWER_IS_BETTER = {"de_ratio"}


@st.cache_data(show_spinner="Loading metrics...")
def _load_metrics():
    return compute_metrics()


@st.cache_data(show_spinner="Loading chunks...")
def _load_chunks():
    chunks = []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def _fmt_value(metric: str, value) -> str:
    if value is None:
        return "—"
    if metric in _PCT_METRICS:
        return f"{value * 100:.1f}%"
    if metric in _DOLLAR_METRICS:
        return f"${value / 1e9:.1f}B"
    if metric in _RATIO_METRICS:
        return f"{value:.2f}x"
    return f"{value:.4g}"


def _color_cells(series: pd.Series, metric: str) -> list[str]:
    valid = series.dropna()
    if valid.empty or len(valid) < 2:
        return [""] * len(series)
    mn, mx = valid.min(), valid.max()
    styles = []
    for v in series:
        if pd.isna(v) or mn == mx:
            styles.append("")
            continue
        if metric in _HIGHER_IS_BETTER:
            intensity = (v - mn) / (mx - mn)
            g = int(180 + intensity * 75)
            styles.append(f"background-color: rgb(200,{g},200); color: #1a1a1a; font-weight: 600")
        else:
            intensity = (mx - v) / (mx - mn)
            g = int(180 + intensity * 75)
            styles.append(f"background-color: rgb(200,{g},200); color: #1a1a1a; font-weight: 600")
    return styles


def _edgar_link(accession: str, ticker: str) -> str:
    cik_raw = COMPANIES.get(ticker, {}).get("cik", "")
    if not cik_raw or not accession or accession == "—":
        return accession
    cik_int = int(cik_raw)
    accession_nodashes = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodashes}/"
    return f"[{accession}]({url})"


def _render_formula_trace(trace: dict):
    formula = trace.get("formula", "N/A")
    ticker = trace.get("ticker", "")
    st.markdown(f"**Formula:** `{formula}`")
    for k, v in trace.items():
        if k in ("formula", "ticker", "fiscal_year", "metric"):
            continue
        if isinstance(v, dict):
            val = v.get("value")
            concept = v.get("concept", "—")
            accession = v.get("accession", "—")
            display = _fmt_value("revenue" if "revenue" in k else k, val) if val is not None else "—"
            accession_md = _edgar_link(accession, ticker)
            st.markdown(
                f"- **{k}**: `{display}` &nbsp; concept=`{concept}` &nbsp; accession={accession_md}",
                unsafe_allow_html=True,
            )


def _fiscal_mismatch_banner(selected_tickers: list):
    mismatched = [
        f"{COMPANIES[t]['name']} ({t})"
        for t in selected_tickers
        if COMPANIES[t].get("fiscal_year_end_month", 12) != 12
    ]
    if mismatched:
        st.warning(
            f"**Fiscal Year Mismatch:** {', '.join(mismatched)} use a non-December fiscal year end. "
            "Year-over-year comparisons with December-fiscal-year companies may not align to the same calendar period.",
            icon="⚠️",
        )


st.title("Comparative Financial Analysis Dashboard")
st.caption("Microsoft · Amazon · Alphabet (Google) — SEC EDGAR Filings")

with st.sidebar:
    st.header("Filters")
    all_tickers = list(COMPANIES.keys())
    ticker_labels = {t: f"{COMPANIES[t]['name']} ({t})" for t in all_tickers}
    selected_tickers = st.multiselect(
        "Companies",
        options=all_tickers,
        default=all_tickers,
        format_func=lambda t: ticker_labels[t],
    )
    selected_years = st.multiselect(
        "Fiscal Years",
        options=sorted(NARRATIVE_TARGET_FYS),
        default=sorted(NARRATIVE_TARGET_FYS),
    )
    if not selected_tickers:
        st.warning("Select at least one company.")
    if not selected_years:
        st.warning("Select at least one fiscal year.")

tab_metrics, tab_rag, tab_audit = st.tabs([
    "📈 Metrics Dashboard",
    "💬 Ask a Question",
    "🔍 Data Audit",
])

with tab_metrics:
    if not selected_tickers or not selected_years:
        st.info("Select companies and fiscal years in the sidebar.")
    else:
        _fiscal_mismatch_banner(selected_tickers)
        all_results = _load_metrics()

        for metric, label in _METRIC_LABELS.items():
            st.subheader(label)
            ct = get_comparison_table(all_results, metric, fiscal_years=selected_years)
            ct = ct[ct["ticker"].isin(selected_tickers)]

            if ct.empty:
                st.caption("No data available.")
                continue

            pivot = ct.pivot(index="fiscal_year", columns="ticker", values="value")
            pivot = pivot[[t for t in selected_tickers if t in pivot.columns]]
            pivot.index.name = "Fiscal Year"

            fmt_pivot = pivot.copy()
            for col in fmt_pivot.columns:
                fmt_pivot[col] = fmt_pivot[col].apply(lambda v: _fmt_value(metric, v))

            cols_in_order = [t for t in selected_tickers if t in pivot.columns]
            styled = pivot[cols_in_order].style.apply(
                lambda s: _color_cells(s, metric), axis=0
            ).format(lambda v: _fmt_value(metric, v))
            st.dataframe(styled, use_container_width=True)

            with st.expander("Formula trace"):
                for ticker in selected_tickers:
                    if ticker not in all_results:
                        continue
                    for fy in sorted(selected_years, reverse=True):
                        if fy not in all_results[ticker]:
                            continue
                        m = all_results[ticker][fy]
                        if metric not in m:
                            continue
                        trace = m[metric].get("formula_trace", {})
                        if trace:
                            st.markdown(f"**{ticker_labels[ticker]} FY{fy}**")
                            _render_formula_trace(trace)

            st.divider()

with tab_rag:
    llm_ready = bool(ANTHROPIC_API_KEY)
    if not llm_ready:
        st.warning(
            "**ANTHROPIC_API_KEY not set.** Add it to your `.env` file to enable natural language Q&A.",
            icon="🔑",
        )

    query = st.text_input(
        "Ask a question about the filings",
        placeholder="e.g. Why did AWS operating margin improve in 2024?",
        disabled=not llm_ready,
    )
    col1, col2 = st.columns(2)
    with col1:
        rag_ticker = st.selectbox(
            "Filter by company (optional)",
            options=["All"] + all_tickers,
            format_func=lambda t: "All companies" if t == "All" else ticker_labels[t],
            disabled=not llm_ready,
        )
    with col2:
        rag_year = st.selectbox(
            "Filter by fiscal year (optional)",
            options=["All"] + sorted(NARRATIVE_TARGET_FYS),
            format_func=lambda y: "All years" if y == "All" else str(y),
            disabled=not llm_ready,
        )

    if st.button("Ask", type="primary", disabled=not llm_ready) and query.strip():
        from synthesis.engine import answer as synthesize

        ticker_arg = None if rag_ticker == "All" else rag_ticker
        fy_arg = None if rag_year == "All" else int(rag_year)

        with st.spinner("Retrieving and synthesizing..."):
            result = synthesize(query.strip(), ticker=ticker_arg, fiscal_year=fy_arg)

        if result["abstained"]:
            _ABSTAIN_MESSAGES = {
                "model_abstained": (
                    "Relevant filing sections were found but the evidence was too thin to produce a verifiable answer. "
                    "This is usually a retrieval signal problem, not an out-of-scope question. "
                    "Select a specific company and year from the sidebar, or rephrase with more targeted terms "
                    "(e.g. add the fiscal year, or name the specific metric or segment)."
                ),
                "ungrounded": (
                    "An answer was generated but could not be verified against the source chunks. "
                    "Try narrowing your company/year filters or rephrasing with more specific language."
                ),
                "out_of_scope": (
                    "This question refers to a company not in the dataset. "
                    "This tool covers Microsoft (MSFT), Amazon (AMZN), and Alphabet (GOOGL)."
                ),
                "insufficient_context": (
                    "Not enough data found to answer. Try broadening your filters."
                ),
                "comparison_unsupported": (
                    "The comparison could not be completed with available evidence. "
                    "This may be because the companies don't share filings from the same fiscal year, "
                    "or the retrieved sections lacked enough overlapping detail for a verifiable side-by-side answer. "
                    "Try specifying a fiscal year, or ask about each company separately."
                ),
            }
            msg = _ABSTAIN_MESSAGES.get(result["reason"], f"Could not answer (reason: {result['reason']}).")
            st.warning(f"**Could not answer.** {msg}", icon="🚫")
        else:
            st.markdown("### Answer")
            st.markdown(result["answer"])

            if result["sources"]:
                with st.expander(f"Source chunks ({len(result['sources'])})"):
                    from retrieval.pipeline import _load_artifacts, _chunks
                    _load_artifacts()
                    for chunk_id in result["sources"]:
                        matching = [c for c in _chunks if c.get("chunk_id") == chunk_id]
                        if matching:
                            c = matching[0]
                            accession = c.get("accession_number", "")
                            accession_md = _edgar_link(accession, c.get("ticker", ""))
                            st.markdown(
                                f"**{ticker_labels.get(c['ticker'], c['ticker'])} "
                                f"FY{c['fiscal_year']}** ({c.get('filing_type', '')}) — "
                                f"accession={accession_md}"
                            )
                            st.text(c["text"][:600] + ("..." if len(c["text"]) > 600 else ""))
                            st.divider()

            if result["formula_traces"]:
                with st.expander(f"XBRL formula traces ({len(result['formula_traces'])})"):
                    for trace in result["formula_traces"]:
                        st.markdown(
                            f"**{trace['ticker']} FY{trace['fiscal_year']} — {trace['metric']}**"
                        )
                        _render_formula_trace(trace)

with tab_audit:
    audit_tab1, audit_tab2 = st.tabs(["XBRL Facts", "Chunk Browser"])

    with audit_tab1:
        st.subheader("Raw XBRL Facts")
        try:
            df_xbrl = pd.read_parquet(XBRL_FACTS_PATH)
            col_t, col_c = st.columns(2)
            with col_t:
                audit_tickers = st.multiselect(
                    "Company",
                    options=sorted(df_xbrl["ticker"].unique()),
                    default=sorted(df_xbrl["ticker"].unique()),
                    key="audit_tickers",
                )
            with col_c:
                audit_concepts = st.multiselect(
                    "XBRL Concept",
                    options=sorted(df_xbrl["concept"].unique()),
                    default=[],
                    key="audit_concepts",
                )
            filtered = df_xbrl[df_xbrl["ticker"].isin(audit_tickers)]
            if audit_concepts:
                filtered = filtered[filtered["concept"].isin(audit_concepts)]
            st.dataframe(
                filtered.sort_values(["ticker", "fiscal_year", "concept"]),
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Could not load XBRL facts: {exc}")

    with audit_tab2:
        st.subheader("MD&A Chunk Browser")
        try:
            chunks = _load_chunks()
            col_t2, col_y2 = st.columns(2)
            with col_t2:
                cb_ticker = st.selectbox(
                    "Company",
                    options=["All"] + all_tickers,
                    format_func=lambda t: "All" if t == "All" else ticker_labels[t],
                    key="cb_ticker",
                )
            with col_y2:
                cb_year = st.selectbox(
                    "Fiscal Year",
                    options=["All"] + sorted(NARRATIVE_TARGET_FYS),
                    format_func=lambda y: "All" if y == "All" else str(y),
                    key="cb_year",
                )
            visible = chunks
            if cb_ticker != "All":
                visible = [c for c in visible if c.get("ticker") == cb_ticker]
            if cb_year != "All":
                visible = [c for c in visible if c.get("fiscal_year") == int(cb_year)]
            st.caption(f"{len(visible)} chunks")
            for c in visible[:50]:
                with st.expander(f"{c.get('ticker')} FY{c.get('fiscal_year')} — {c.get('chunk_id')}"):
                    st.text(c.get("text", ""))
            if len(visible) > 50:
                st.caption(f"Showing 50 of {len(visible)}. Narrow filters to see more.")
        except Exception as exc:
            st.error(f"Could not load chunks: {exc}")

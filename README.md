# Financial Analysis Dashboard

Comparative financial analysis dashboard for Microsoft, Amazon, and Alphabet built on SEC EDGAR public filings. It uses a two-lane pipeline: XBRL for numbers and hybrid RAG for narrative. Every metric traces back to a source accession number.

Built as a take-home exercise for CustomerInsights.AI (June 2026).

---

## What it does

- Answers natural-language questions about MSFT, AMZN, and GOOGL using their 10-K and 10-Q filings from FY2022-2024
- Computes derived metrics (CAGR, gross/operating/net margins, FCF, D/E ratio) directly from XBRL SEC filings, with no LLM involved in the math
- Links material metric changes (>10% YoY) to the relevant MD&A narrative automatically
- Compares companies head-to-head when the query names two or more companies with comparison phrasing
- Refuses to answer when evidence is insufficient rather than speculating

---

## Architecture

The pipeline has two lanes that merge at answer synthesis. Every query goes through a keyword-based router before any data is fetched.

```
User Query
    |
    v
[Query Router]  --keyword overlap-->  xbrl / narrative / hybrid / comparison
                                             |                |
                                     [XBRL Lane]     [Narrative Lane]
                                          |                  |
                                   SEC Company          BM25 + FAISS
                                   Facts API            Index Search
                                          |                  |
                                   compute_metrics()     RRF Merge
                                   formula_trace          top_k=8
                                          |                  |
                                          +--------+---------+
                                                   |
                                          [Sonnet Synthesis]
                                          cites [concept=X, accession=Y]
                                          cites [chunk_id=Z]
                                                   |
                                    [Haiku Grounding Check]
                                      |                  |
                                    PASS               FAIL / INSUFFICIENT_CONTEXT
                                      |                  |
                                 Answer +        [Query Rewrite + Retry]
                                 Sources          (narrative/hybrid only)
                                                          |
                                                       still fails
                                                          |
                                                       Abstain
```

**XBRL lane**: `compute_metrics()` queries the SEC Company Facts API and returns values with formula traces pointing to the specific accession number that sourced each figure. The LLM never touches the numbers; it only formats and explains them.

**Narrative lane**: `retrieve()` runs BM25 and FAISS cosine search in parallel across 569 chunks (MD&A sections only: Item 7 from 10-Ks, Item 2 from 10-Qs), then merges via Reciprocal Rank Fusion with a FAISS cosine bonus (`rerank_alpha=0.3`). The actual cosine score feeds back into the RRF score rather than being discarded, so semantically close chunks get a direct boost on top of keyword signal.

**Comparison route**: when a query contains comparison language (`vs`, `compare`, `difference`, etc.) and names two or more companies, the engine routes to `_answer_comparison()`. It aligns fiscal years to the latest year available in both the XBRL data and the narrative corpus, retrieves evidence per company using a focused per-company subquery, and calls a structured comparison prompt that instructs Sonnet to produce named company sections with a "Key differences" block.

**Grounding self-check**: after synthesis, Haiku verifies the answer against its source data. The check is strict for XBRL-dominant answers (every number must be directly supported) and lenient for narrative answers (consistency with chunks, not verbatim coverage). This split was needed because narrative answers paraphrase and synthesize rather than copy verbatim.

---

## Directory structure

```
.
├── app.py                        # Streamlit entry point
├── config.py                     # Loads settings.yaml and companies.yaml at import time
├── companies.yaml                # Company CIKs, fiscal year ends, query aliases
├── settings.yaml                 # Models, retrieval params, XBRL concept aliases
│
├── ingestion/
│   ├── xbrl.py                   # Fetches SEC Company Facts JSON, filters annual periods
│   └── narrative.py              # Downloads HTML filings, extracts MD&A, chunks, embeds
│
├── metrics/
│   └── compute.py                # Derives revenue growth, margins, FCF, D/E, CAGR with traces
│
├── retrieval/
│   └── pipeline.py               # BM25 + FAISS retrieval, RRF merge with cosine bonus
│
├── synthesis/
│   └── engine.py                 # Query router, answer(), comparison path, grounding check
│
├── evaluation/
│   ├── eval.py                   # 81-question eval suite with 7 scoring metrics
│   └── narrative_questions.yaml  # Hand-written narrative, hybrid, abstain, comparison questions
│
├── tests/
│   ├── sanity_phase*.py          # Phase-by-phase sanity checks (no API calls needed)
│   └── check_eval.py             # Dry-run eval smoke test
│
├── data/
│   ├── eval_results.json         # Latest eval run output
│   └── xbrl_facts.parquet        # Cached XBRL fetch (rebuilt by ingestion/xbrl.py)
│
├── WRITEUP.md                    # Architecture reasoning, evaluation analysis, failure diagnosis
└── requirements.txt
```

The `data/filings/` directory (HTML filing cache) and generated index files (`faiss.index`, `chunks.jsonl`, `chunk_meta.pkl`) are excluded from the repo. Run `python ingestion/narrative.py` to rebuild them.

---

## Setup

Requirements: Python 3.11+, Anthropic API key.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

**Build the narrative corpus** (first run only, downloads 9 filings, around 5-10 minutes):

```bash
python ingestion/narrative.py
```

To rebuild with the boilerplate filter active after the first build:

```bash
python ingestion/narrative.py --force
```

**Run the dashboard**:

```bash
streamlit run app.py
```

**Run sanity checks** (no API key or corpus needed):

```bash
python tests/sanity_phase5.py
```

**Run the full eval suite** (requires API key and built corpus):

```bash
python evaluation/eval.py
```

---

## Document sources

All filings sourced from SEC EDGAR public archives.

| Company | Ticker | CIK | Filings covered |
|---------|--------|-----|-----------------|
| Microsoft | MSFT | 0000789019 | 10-K FY2022-2024, 10-Q Q2 each year |
| Amazon | AMZN | 0001018724 | 10-K FY2022-2024, 10-Q Q2 each year |
| Alphabet | GOOGL | 0001652044 | 10-K FY2022-2024, 10-Q Q2 each year |

XBRL data is fetched live from `https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json`. HTML filings are downloaded from `https://www.sec.gov/Archives/edgar/data/` and cached locally in `data/filings/`.

---

## Design choices

**Two-lane XBRL + RAG separation**: XBRL data is structured and machine-readable; every number has a tagged concept and accession number. Mixing it into the RAG corpus would lose that structure. Keeping them separate means numeric answers are always derived deterministically from structured data, while the LLM handles only prose synthesis.

**Keyword routing over an LLM classifier**: the router is fully deterministic, adds zero latency, and costs nothing. With two well-separated keyword sets, the boundary cases are genuinely ambiguous hybrid questions, which the router correctly classifies as `hybrid`. Across 81 eval questions, route accuracy is 100%.

**bge-small-en-v1.5 over larger embedding models**: the corpus is about 570 chunks. Exact FAISS search on CPU is fast at this scale. The larger `bge-large-en-v1.5` (1024 dims, 3-4x slower) would add latency for marginal recall improvement on well-formed financial text.

**Haiku for grounding, Sonnet for synthesis**: Haiku answers a binary YES/NO from a short, fixed prompt. Sonnet handles multi-document synthesis where context window management matters. Using Sonnet for the grounding check would double API cost per query for a task that doesn't need that depth.

**Why not LangGraph**: the pipeline is linear: route, fetch, synthesize, check, optional retry, return. There is no shared state across steps and no cyclic branching. A plain function call chain does the same thing with less overhead.

---

## Evaluation results

| Metric | Value |
|--------|-------|
| Route accuracy | 100% (81/81) |
| Citation (grounding) rate | 29.9% of answer sentences cited |
| Hallucination count | 2 / 78 answered questions (2.6%) |
| Abstain accuracy | 71.8% |

The 2 hallucinations share the same root cause: AMZN FCF shows `accession=None` because Amazon uses `PaymentsForCapitalExpenditures` for CapEx while the formula trace only propagates the accession from the primary alias. The value (-$16.89B for FY2022) matches public records; only the source citation is broken.

See [WRITEUP.md](WRITEUP.md) for full interpretation, failure diagnosis, and executive trust assessment.

---

## Future work

| Priority | Item |
|----------|------|
| 1 | Fix AMZN FCF accession trace: `_pick_best_value()` already knows which alias matched, it just doesn't propagate its accession into the formula trace |
| 2 | Auto-generate narrative eval questions from chunk metadata, which would eliminate the hand-written question bottleneck |
| 3 | Calendar-normalize MSFT fiscal year: currently shows a warning; a June-to-December alignment would make cross-company YoY comparisons accurate |
| 4 | ML-based query router to handle paraphrased qualitative questions that lack expected keywords |
| 5 | Automatic XBRL concept alias discovery to catch silent `None` values when a company files under a non-standard concept name |

# Cloud RAG — Financial Analysis Dashboard
## Architecture & Evaluation Writeup

---

## 1. System Architecture

The pipeline has two lanes that merge at answer synthesis. Every query goes through a keyword-based router that classifies it as `xbrl`, `narrative`, `hybrid`, or `comparison` before any data is fetched.

```
User Query
    |
    v
[Query Router]  --keyword overlap-->  xbrl / narrative / hybrid / comparison
    |                                        |           |
    |                              [XBRL Lane]   [Narrative Lane]
    |                                   |               |
    |                            SEC Company       BM25 + FAISS
    |                            Facts API         Index Search
    |                                   |               |
    |                            compute_metrics()   RRF Merge
    |                            formula_trace        top_k=8
    |                                   |               |
    |                                   +-------+-------+
    |                                           |
    v                                    [Sonnet Synthesis]
[Haiku Grounding Check]  <-----------  "Answer from ONLY data below"
    |                                    cites [concept=X, accession=Y]
    |  YES                               cites [chunk_id=Z]
    v
  Answer + Sources
    |
    | NO (or INSUFFICIENT_CONTEXT)
    v
[Query Rewrite + Retry]  (narrative/hybrid only, single retry)
    |
    | still fails
    v
  Abstain  -->  st.warning to user
```

**XBRL lane**: `compute_metrics()` returns values with formula traces pointing to the specific SEC accession number that sourced each figure. No LLM is involved in computing numbers. The model only formats and explains them.

**Narrative lane**: `retrieve()` runs BM25 and FAISS cosine search in parallel, then merges via Reciprocal Rank Fusion (k=60). Only the MD&A section (Item 7, 10-K and Item 2, 10-Q) is indexed: 569 chunks across 18 filings (MSFT, AMZN, GOOGL; FY2022-2024; 10-K and 10-Q each).

**Grounding self-check**: After synthesis, Haiku verifies the answer against its source data. For XBRL-dominant answers it checks that every number is directly supported by the XBRL block. For narrative-only answers it uses a softer check: consistency with retrieved chunks, not strict citation coverage. That split was added after early testing found narrative synthesis answers being rejected as "ungrounded" because they paraphrase and synthesize rather than copy verbatim.

**Key files**:
- `synthesis/engine.py`: query router, answer dispatch, comparison path, grounding check
- `retrieval/pipeline.py`: BM25 + FAISS retrieval, RRF merge with cosine bonus
- `metrics/compute.py`: all derived metrics with formula traces
- `ingestion/narrative.py`: MD&A extraction, chunking, embedding
- `evaluation/eval.py`: 81-question eval suite with 7 scoring metrics
- `app.py`: Streamlit UI, sidebar filters, source expanders

---

## 2. Stack Decisions

**Why not LangGraph**: LangGraph is built for cyclic, stateful agent graphs where execution can loop back through nodes conditionally. This pipeline is linear: route, fetch, synthesize, check, optional retry, return. There is no shared state across steps, no branching based on accumulated graph state, and no need for a persistent agent thread. Adding LangGraph would add a framework dependency that enables nothing the plain function call chain doesn't already do. The retry path is a single conditional `if` block, not a graph.

**Why Haiku for grounding and Sonnet for synthesis**: Haiku answers a binary YES/NO question with a short prompt and fixed output. That is the right tier for a lightweight verification pass. Sonnet handles multi-document synthesis across mixed XBRL and chunk data where context window management and nuanced reasoning matter. Using Sonnet for the grounding check would double API cost per query for a task that doesn't need that capability.

**Why bge-small-en-v1.5 over larger embedding models**: The corpus is small, around 570 chunks. At this scale, exact FAISS search is fast on CPU, so model throughput is not the bottleneck. The larger `bge-large-en-v1.5` (1024 dims, 3-4x slower on CPU) would add around 3 seconds per query for marginal recall improvement on well-formed financial text. The tradeoff favors the smaller model here.

**Why keyword routing over an LLM classifier**: A keyword router is fully deterministic, adds zero latency, and costs nothing. With two well-separated keyword sets (`_XBRL_KEYWORDS` and `_NARRATIVE_KEYWORDS`), the boundary cases are genuinely ambiguous hybrid questions, which the router correctly classifies as `hybrid` anyway. An LLM classifier would be more accurate on edge cases but would add around 100ms and 200 input tokens per query. The current approach achieves 100% route accuracy on the 81-question eval set.

---

## 3. Evaluation Results

**Eval suite**: 81 questions: 72 auto-generated (factual XBRL and YoY comparison) + 6 hand-written (narrative, hybrid, abstain) + 3 comparison questions.

| Metric | Value |
|--------|-------|
| Route accuracy | 100% (81/81) |
| Citation (grounding) rate | 29.9% of sentences cited |
| Hallucination count | 2 / 78 (2.6%) |
| Abstain accuracy | 71.8% |

**On citation rate**: 29.9% measures the fraction of answer sentences that carry a `[concept=X]` or `[chunk_id=Z]` citation. XBRL answers attach citations to every number. Narrative answers produce explanatory prose where transitional and contextual sentences carry no citation by design. The metric captures compliance with the citation instruction, not answer quality.

**On abstain accuracy**: The pipeline abstains on 71.8% of questions it should abstain on (the `should_abstain=True` subset). The main failure mode is over-answering: Sonnet synthesizes a plausible response from partially-relevant chunks instead of returning `INSUFFICIENT_CONTEXT`. This is a known risk with capable LLMs on financial text. The data is real, the model is fluent, and the line between "relevant" and "tangential" is subjective.

**Executive trust assessment**: For numeric metrics (revenue, margin, FCF, CAGR), the answers are derived directly from XBRL filing data with full accession traceability. These can be verified against the primary source in one click from the formula trace expander. For narrative synthesis (strategy, segment discussion), the answer is a synthesis of MD&A text and should be treated as a first-pass summary, not a primary source. Cross-reference the source chunks shown below the answer before relying on any specific claim.

**What to fix first**: The 2 hallucination-flagged answers both have the right value but a broken citation (`accession=None`). Fixing the formula trace propagation in `_pick_best_value()` would bring that to zero with a small, targeted code change. After that, the abstain accuracy at 71.8% is the more meaningful gap since it means the system sometimes answers questions it should decline on.

---

## 4. Most Interesting Insight

The most striking pattern the dashboard surfaces is Amazon's free cash flow swing: from -$16.89 billion in FY2022 to strongly positive territory by FY2024, a roughly $60B reversal in two years. The XBRL lane derives this directly from operating cash flow minus capital expenditures, with full accession traceability, so the numbers themselves are not in question.

What makes it interesting is the quant-to-narrative linkage. The system automatically flags the FCF swing as a material move (>10% YoY) and retrieves the corresponding MD&A passages, where management explicitly attributes the FY2022 capex intensity to fulfillment network expansion post-COVID and the FY2024 improvement to AWS segment margin growth and reduced fulfillment overhead. The dashboard surfaces both the number and the explanation in a single answer, grounded in citations from the actual filings.

**Confidence level**: High for the direction and order of magnitude. The XBRL values trace to primary SEC filings and match publicly reported figures. Lower for the narrative attribution. The MD&A linkage depends on retrieval quality, and if the retrieved chunks are from the wrong section or year, the explanation can be plausible but imprecise. The source chunks are shown below every answer for exactly this reason.

One caveat: the FY2022 AMZN FCF answer shows `accession=None` on the CapEx component (the known alias gap described in Failure Analysis), so the formula trace for that specific year is incomplete even though the value is correct.

---

## 5. Failure Analysis

**Failed case**: "What was Amazon free cash flow in FY2022?" returned `-$16.89 billion [concept=None, accession=None]`.

**Root cause**: AMZN uses `PaymentsForCapitalExpenditures` for capital expenditure, while MSFT and GOOGL use `PaymentsToAcquirePropertyPlantAndEquipment`. The alias map in `settings.yaml` resolves the value correctly, but `compute_metrics()` formula_trace only propagates the accession number when the matched concept is the first entry in the alias list. For AMZN's non-primary alias, the accession lookup returns `None`. The value itself (-$16.89B) matches public records; only the source citation is broken.

**What would fix it**: Extend the formula_trace builder to propagate accession from whichever alias actually matched, not only the primary alias. The `_pick_best_value()` function already knows which concept it picked; it just does not pass that concept's accession into the trace dict.

---

## 6. AI Tool Usage

**Claude Sonnet 4 (synthesis)**: Handles all final answer generation. The prompt is written manually. The system prompt enforces a strict citation rule: every number must be followed by `[concept=X, accession=Y]` and every narrative claim by `[chunk_id=Z]`. If the data is insufficient it must return the literal string `INSUFFICIENT_CONTEXT`. The prompt went through three iterations. The initial version produced answers that omitted citations on units and percentage conversions. The current version adds "Be concise. Do not speculate beyond what the data shows," which reduced hallucination on margin questions.

**Claude Haiku 4.5 (grounding self-check + query rewrite)**: Two uses. First, the post-synthesis grounding check: a 10-token max response from a prompt that asks whether the answer is consistent with the provided data. The prompt distinguishes numeric XBRL checks (strict: "Is every number directly supported?") from narrative checks (lenient: "Is the answer free of claims clearly contradicted by the chunks?"). This distinction was added manually after observing false abstains on strategy questions in early testing. Second, query rewriting on `INSUFFICIENT_CONTEXT`: a 100-token rewrite pass that adds company and fiscal year context to improve retrieval recall on a second attempt.

**bge-small-en-v1.5 (embedding)**: Used for FAISS vector encoding of chunks and query encoding at retrieval time. No manual prompting: standard sentence transformer `encode()` with `normalize_embeddings=True` for cosine similarity via inner product.

**Which steps were implemented without LLM calls**: XBRL parsing, metrics computation, formula trace construction, BM25 retrieval, FAISS retrieval, RRF merging, routing, and the abstain decision. The LLM is involved in exactly three places: synthesis, grounding check, and query rewrite.

**One specific override**: The grounding check initially used a single prompt for all query types: "Is every factual claim directly supported?" This caused all narrative synthesis answers to fail the check because they paraphrase and combine multiple sources rather than quoting them directly. After the first live test showed "cloud strategy" questions consistently returning `ungrounded`, the prompt was split into two variants keyed on whether XBRL data is present in the response. The XBRL-present path remains strict; the narrative-only path uses a consistency check instead.

**Where the framework helped**: LangChain's `BM25Retriever` and FAISS wrappers handled the retrieval plumbing without any custom vector math. `@st.cache_data` wrapped `compute_metrics()` (an expensive multi-company XBRL fetch) and handled caching without any extra code. The sentence-transformers `encode()` call with `normalize_embeddings=True` gave cosine similarity via inner product without a separate normalization step.

**Where I dropped to raw API calls**: The XBRL ingestion uses `httpx` directly against SEC EDGAR endpoints rather than any LangChain document loader. EDGAR's response format is structured JSON, not a document, and the LangChain loaders added abstraction that made it harder to extract the accession number alongside the value. Dropping to a direct HTTP call let the ingestion stay deterministic and keep the accession in scope throughout the pipeline. Similarly, the Haiku grounding check uses the Anthropic SDK directly, not a LangChain `LLMChain`, because the prompt is a fixed two-variant template with a binary output. The chain abstraction added nothing for a call that simple.

---

## 7. Future Work

The most impactful improvements not implemented due to time:

1. **Formula trace accession propagation for non-primary aliases** (see Failure Analysis above): fixes the 2 hallucination-flagged cases and improves source auditability for AMZN.
2. **Auto-generated narrative eval questions**: currently 6 of the 81 eval questions are hand-written; templating over chunk metadata would eliminate this manual step and let the suite grow with new filings.
3. **Fiscal calendar normalization for MSFT**: MSFT's June fiscal year creates a subtle misalignment in cross-company YoY comparisons that the current dashboard flags with a warning but does not correct.
4. **ML-based query router**: the keyword router misclassifies paraphrased qualitative questions ("What drove the margin?") that lack the expected `_NARRATIVE_KEYWORDS`. A lightweight fine-tuned classifier or zero-shot LLM routing step would handle these without keyword maintenance.

Each of the above has a clear next-step implementation path in the codebase. They were scoped out due to time, not technical blockers.

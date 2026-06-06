"""Phase 2 sanity test — verifies narrative ingestion output."""
import json
import pickle
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import (
    CHUNK_META_PATH,
    CHUNKS_PATH,
    COMPANIES,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    NARRATIVE_TARGET_FYS,
    TOP_K_RETRIEVAL,
)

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


print("\n=== Phase 2 Sanity Test ===\n")

# 1. Artifact files exist
for path, name in [
    (CHUNKS_PATH, "chunks.jsonl"),
    (FAISS_INDEX_PATH, "faiss.index"),
    (CHUNK_META_PATH, "chunk_meta.pkl"),
]:
    check(f"{name} exists", Path(path).exists())

# 2. Load chunks.jsonl
try:
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    check("chunks.jsonl loads without error", True)
    check("chunks.jsonl has entries", len(chunks) > 0)
    print(f"  -> {len(chunks)} total chunks")
except Exception as exc:
    check(f"chunks.jsonl loads ({exc})", False)
    sys.exit(1)

# 3. Required metadata fields
required_fields = [
    "ticker", "company_name", "period_end", "fiscal_year",
    "filing_type", "accession_number", "section", "chunk_id", "text",
]
for field in required_fields:
    missing = sum(1 for c in chunks if field not in c or c[field] is None)
    check(f"Field present in all chunks: {field} (missing={missing})", missing == 0)

# 4. All target companies and fiscal years covered
for ticker in COMPANIES:
    company_chunks = [c for c in chunks if c["ticker"] == ticker]
    check(f"{ticker}: has chunks", len(company_chunks) > 0)
    for fy in NARRATIVE_TARGET_FYS:
        fy_chunks = [c for c in company_chunks if c["fiscal_year"] == fy]
        check(
            f"{ticker} FY{fy}: has chunks (found {len(fy_chunks)})",
            len(fy_chunks) > 0,
        )

# 5. Section tag
bad_sections = [c for c in chunks if c.get("section") != "mda"]
check(f"All chunks have section='mda' (bad={len(bad_sections)})", len(bad_sections) == 0)

# 6. No empty text chunks
empty = [c for c in chunks if not c.get("text", "").strip()]
check(f"No empty text chunks (found {len(empty)})", len(empty) == 0)

# 7. Chunk size sanity
text_lens = [len(c["text"]) for c in chunks]
min_len, max_len = min(text_lens), max(text_lens)
check(f"All chunks >= 50 chars (min={min_len})", min_len >= 50)
check(f"No chunks > 4096 chars (max={max_len})", max_len <= 4096, fatal=False)

# 8. FAISS index
try:
    import faiss
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    check("FAISS index loads", True)
    check(
        f"FAISS size matches chunks ({index.ntotal} == {len(chunks)})",
        index.ntotal == len(chunks),
    )
    check("FAISS embedding dim is 384 (bge-small)", index.d == 384)
except Exception as exc:
    check(f"FAISS index loads ({exc})", False)

# 9. Chunk metadata pickle
try:
    with open(CHUNK_META_PATH, "rb") as f:
        meta = pickle.load(f)
    check("chunk_meta.pkl loads", True)
    check(
        f"Metadata count matches chunks ({len(meta)} == {len(chunks)})",
        len(meta) == len(chunks),
    )
except Exception as exc:
    check(f"chunk_meta.pkl loads ({exc})", False)

# 10. FAISS smoke query
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)
    q_emb = model.encode(["cloud revenue growth"], normalize_embeddings=True).astype("float32")
    D, I = index.search(q_emb, TOP_K_RETRIEVAL)
    check(f"FAISS smoke query returns {TOP_K_RETRIEVAL} results", len(I[0]) == TOP_K_RETRIEVAL)
    check("All result indices valid", all(0 <= idx < len(chunks) for idx in I[0]))
    top_chunk = chunks[I[0][0]]
    print(f"  -> Top result: {top_chunk['ticker']} FY{top_chunk['fiscal_year']} "
          f"(score={D[0][0]:.3f}) | {top_chunk['text'][:120]}...")
except Exception as exc:
    check(f"FAISS smoke query ({exc})", False)

print(f"\n{'='*35}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED — fix before Phase 3.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 2 complete.")

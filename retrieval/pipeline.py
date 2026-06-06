import pickle
import re
import sys
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CHUNK_META_PATH,
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    RERANK_ALPHA,
    TOP_K_RETRIEVAL,
)

_RRF_K = 60

_bm25: Optional[BM25Okapi] = None
_chunks: Optional[list] = None
_faiss_index: Optional[faiss.Index] = None
_embedder: Optional[SentenceTransformer] = None


def _load_artifacts() -> None:
    global _bm25, _chunks, _faiss_index, _embedder

    if _embedder is not None:
        return

    with open(CHUNK_META_PATH, "rb") as f:
        chunks_loaded = pickle.load(f)

    tokenized = [re.findall(r'\w+', c["text"].lower()) for c in chunks_loaded]
    bm25_loaded = BM25Okapi(tokenized)
    faiss_loaded = faiss.read_index(str(FAISS_INDEX_PATH))
    embedder_loaded = SentenceTransformer(EMBEDDING_MODEL)

    _chunks = chunks_loaded
    _bm25 = bm25_loaded
    _faiss_index = faiss_loaded
    _embedder = embedder_loaded


def _rrf_merge(
    bm25_ids: list[int],
    faiss_ids: list[int],
    faiss_cos: dict[int, float],
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for rank, idx in enumerate(bm25_ids):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rank + _RRF_K)
    for rank, idx in enumerate(faiss_ids):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rank + _RRF_K)
        cos = faiss_cos.get(idx, 0.0)
        if cos > 0:
            scores[idx] += RERANK_ALPHA * cos
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def retrieve(
    query: str,
    ticker: Optional[str] = None,
    fiscal_year: Optional[int] = None,
    top_k: int = TOP_K_RETRIEVAL,
) -> dict:
    _load_artifacts()

    pool = list(range(len(_chunks)))
    if ticker or fiscal_year:
        pool = [
            i for i in pool
            if (ticker is None or _chunks[i].get("ticker") == ticker)
            and (fiscal_year is None or _chunks[i].get("fiscal_year") == fiscal_year)
        ]

    if not pool:
        return {"query": query, "chunks": [], "rrf_scores": [], "filters": {"ticker": ticker, "fiscal_year": fiscal_year}}

    pool_set = set(pool)

    tokenized_query = re.findall(r'\w+', query.lower())
    bm25_scores = _bm25.get_scores(tokenized_query)
    bm25_ranked = [i for i in np.argsort(bm25_scores)[::-1] if i in pool_set]

    query_vec = _embedder.encode([query], normalize_embeddings=True).astype("float32")
    faiss_scores, faiss_ids = _faiss_index.search(query_vec, len(_chunks))
    faiss_cos = {
        int(i): float(s)
        for i, s in zip(faiss_ids[0], faiss_scores[0])
        if int(i) >= 0 and int(i) in pool_set
    }
    faiss_ranked = list(faiss_cos.keys())

    merged = _rrf_merge(bm25_ranked, faiss_ranked, faiss_cos)

    top = merged[:top_k]
    result_chunks = []
    rrf_scores = []
    for idx, score in top:
        chunk = dict(_chunks[idx])
        chunk["chunk_index"] = idx
        result_chunks.append(chunk)
        rrf_scores.append(round(score, 6))

    return {
        "query": query,
        "chunks": result_chunks,
        "rrf_scores": rrf_scores,
        "filters": {"ticker": ticker, "fiscal_year": fiscal_year},
    }

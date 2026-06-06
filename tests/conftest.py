import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from config import EMBEDDING_MODEL

def pytest_configure(config):
    """Pre-download the embedding model before any test runs.

    bge-small-en-v1.5 must be fetched from HuggingFace on first use.
    Without this, retrieval tests that import pipeline.py will fail in
    network-restricted environments only on the very first run.
    """
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer(EMBEDDING_MODEL)
    except Exception:
        pass

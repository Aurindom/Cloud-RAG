import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent


def _load_yaml(filename: str) -> dict:
    path = BASE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            f"Copy .env.example to .env and fill in the values."
        )
    return value


_companies_cfg = _load_yaml("companies.yaml")
_settings = _load_yaml("settings.yaml")

EDGAR_HEADERS = {
    "User-Agent": f"{_require_env('EDGAR_USER_NAME')} {_require_env('EDGAR_USER_EMAIL')}",
    "Accept-Encoding": "gzip, deflate",
}

HAIKU_MODEL = _settings["models"]["haiku"]
SONNET_MODEL = _settings["models"]["sonnet"]

COMPANIES: dict = _companies_cfg["companies"]

TICKER_QUERY_ALIASES: dict = {
    alias: ticker
    for ticker, info in COMPANIES.items()
    for alias in info.get("query_aliases", [])
}

XBRL_CONCEPTS: list = _settings["xbrl_concepts"]
XBRL_CONCEPT_ALIASES: dict = _settings["xbrl_concept_aliases"]

EDGAR_BASE_URL: str = _settings["edgar"]["base_url"]
EDGAR_COMPANY_FACTS_URL: str = _settings["edgar"]["company_facts_url"]
EDGAR_SUBMISSIONS_URL: str = _settings["edgar"]["submissions_url"]
EDGAR_FILING_ARCHIVE_URL: str = _settings["edgar"]["filing_archive_url"]
EDGAR_RATE_LIMIT_DELAY: float = _settings["edgar"]["rate_limit_delay"]

NARRATIVE_TARGET_FYS: list = _settings["narrative"]["target_fiscal_years"]
EMBEDDING_MODEL: str = _settings["narrative"]["embedding_model"]
CHARS_PER_TOKEN: int = _settings["narrative"]["chars_per_token"]

DATA_DIR = BASE_DIR / "data"
FILINGS_DIR = DATA_DIR / "filings"
XBRL_FACTS_PATH = DATA_DIR / "xbrl_facts.parquet"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
CHUNK_META_PATH = DATA_DIR / "chunk_meta.pkl"

CHUNK_SIZE: int = _settings["retrieval"]["chunk_size"]
CHUNK_OVERLAP: int = _settings["retrieval"]["chunk_overlap"]
TOP_K_RETRIEVAL: int = _settings["retrieval"]["top_k"]
RERANK_ALPHA: float = float(_settings["retrieval"].get("rerank_alpha", 0.3))

MATERIAL_DELTA_THRESHOLD: float = _settings["analysis"]["material_delta_threshold"]

CAGR_START_YEAR: int = _settings["metrics"]["cagr_start_year"]
CAGR_END_YEAR: int = _settings["metrics"]["cagr_end_year"]

ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")


def validate_llm_ready() -> None:
    """Call this before any LLM operation to fail fast with a clear message."""
    if not ANTHROPIC_API_KEY:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY is not set. Add it to your .env file."
        )

import json
import logging
import pickle
import re
import sys
import time
from datetime import date as _date
from pathlib import Path

import faiss
import numpy as np
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CHARS_PER_TOKEN,
    CHUNK_META_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_PATH,
    COMPANIES,
    DATA_DIR,
    EDGAR_FILING_ARCHIVE_URL,
    EDGAR_HEADERS,
    EDGAR_RATE_LIMIT_DELAY,
    EDGAR_SUBMISSIONS_URL,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    FILINGS_DIR,
    NARRATIVE_TARGET_FYS,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_SECTION = "mda"
_MIN_MDA_CHARS = 1000
_MDA_CAP_CHARS = 120000
_MAX_SEGMENT_CHARS = 100000


def _fetch_submissions(cik: str) -> dict:
    url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
    resp = requests.get(url, headers=EDGAR_HEADERS, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"EDGAR submissions API {resp.status_code} for CIK {cik}")
    return resp.json()


def _parse_filings_block(block: dict, target_set: set) -> dict:
    # Key: (fy, form_prefix) so 10-K and 10-Q are tracked independently per year
    found: dict = {}
    forms = block.get("form", [])
    accessions = block.get("accessionNumber", [])
    report_dates = block.get("reportDate", [])
    primary_docs = block.get("primaryDocument", [])
    filing_dates = block.get("filingDate", [])

    for i, form in enumerate(forms):
        if form not in ("10-K", "10-K/A", "10-Q"):
            continue
        report_date = report_dates[i] if i < len(report_dates) else ""
        if not report_date:
            continue
        try:
            period_end = _date.fromisoformat(report_date)
        except ValueError:
            continue
        fy = period_end.year
        if fy not in target_set:
            continue
        form_prefix = "10-K" if form in ("10-K", "10-K/A") else "10-Q"
        key = (fy, form_prefix)
        filing_date = filing_dates[i] if i < len(filing_dates) else ""
        if key not in found or found[key]["filing_date"] < filing_date:
            found[key] = {
                "accession_nodashes": accessions[i].replace("-", "") if i < len(accessions) else "",
                "accession_formatted": accessions[i] if i < len(accessions) else "",
                "period_end": period_end,
                "fiscal_year": fy,
                "primary_doc": primary_docs[i] if i < len(primary_docs) else "",
                "filing_date": filing_date,
                "form": form,
            }
    return found


def _find_target_filings(submissions: dict, target_fiscal_years: list) -> list:
    target_set = set(target_fiscal_years)
    found = _parse_filings_block(
        submissions.get("filings", {}).get("recent", {}), target_set
    )

    # EDGAR paginates older filings; fetch additional pages for missing targets
    covered_years = {k[0] for k in found.keys()}
    if not target_set.issubset(covered_years):
        min_target_year = min(target_fiscal_years)
        for file_entry in submissions.get("filings", {}).get("files", []):
            covered_years = {k[0] for k in found.keys()}
            if target_set.issubset(covered_years):
                break
            file_name = file_entry.get("name", "")
            filing_to = file_entry.get("filingTo", "")
            if filing_to and filing_to < f"{min_target_year - 1}-01-01":
                continue
            try:
                url = f"https://data.sec.gov/submissions/{file_name}"
                resp = requests.get(url, headers=EDGAR_HEADERS, timeout=30)
                if resp.status_code == 200:
                    found.update(_parse_filings_block(resp.json(), target_set))
                time.sleep(EDGAR_RATE_LIMIT_DELAY)
            except Exception as exc:
                logger.warning(f"Could not fetch additional submissions page {file_name}: {exc}")

    return list(found.values())


def _build_filing_url(cik: str, accession_nodashes: str, document: str) -> str:
    cik_int = int(cik)
    return EDGAR_FILING_ARCHIVE_URL.format(
        cik=cik_int, accession=accession_nodashes, document=document
    )


def _fetch_html(url: str) -> str:
    resp = requests.get(url, headers=EDGAR_HEADERS, timeout=90)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code} fetching {url}")
    resp.encoding = resp.apparent_encoding or "utf-8"
    return resp.text


def _extract_section(text: str, start_re: re.Pattern, end_re: re.Pattern, label: str) -> str:
    best = ""
    for m in start_re.finditer(text):
        candidate = text[m.start():]
        end_m = end_re.search(candidate)
        if end_m:
            if end_m.start() < _MIN_MDA_CHARS:
                continue
            if end_m.start() > _MAX_SEGMENT_CHARS:
                continue
            segment = candidate[:end_m.start()].strip()
        else:
            segment = candidate[:_MDA_CAP_CHARS].strip()
        if len(segment) > len(best):
            best = segment
    if not best:
        logger.warning(f"{label} section not found in filing")
    return best


def _extract_mda(html: str, form: str = "10-K") -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)

    if form == "10-Q":
        # Exclude cross-references: "Item 2 of this Form", "Item 2; see also"
        start_re = re.compile(r"Item\s+2\b(?!\s+of\b)(?!\s*[;\"‘’“”'])", re.IGNORECASE)
        # Require newline prefix so mid-sentence "see Item 3" citations don't fire
        end_re = re.compile(r"\n\s*Item\s+3\b(?!\s+of\b)(?!\s+as\b)", re.IGNORECASE)
        return _extract_section(text, start_re, end_re, "10-Q Item 2 MD&A")

    # Exclude: "Item 7 of this Form", "Item 7;" (Legal Matters refs), "Item 7 'Management's..." (quoted refs)
    start_re = re.compile(
        r"Item\s+7\b(?!\s*[Aa])(?!\s+of\b)(?!\s*[;\"‘’“”'])",
        re.IGNORECASE,
    )
    # Require newline prefix so mid-sentence citations ("see Item 8 as well as...") don't fire
    end_re = re.compile(r"\n\s*Item\s+(?:7A|8)\b(?!\s+of\b)(?!\s+as\b)(?!\s+in\b)", re.IGNORECASE)
    return _extract_section(text, start_re, end_re, "10-K Item 7 MD&A")


def _is_boilerplate(text: str) -> bool:
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return True
    words = re.findall(r'\w+', text)
    if len(words) < 30:
        return True
    if len(lines) >= 5:
        short_count = sum(1 for l in lines if len(l) < 45)
        if short_count / len(lines) > 0.65:
            return True
    return False


def _chunk_text(text: str, metadata: dict) -> list:
    chunk_chars = CHUNK_SIZE * CHARS_PER_TOKEN
    overlap_chars = CHUNK_OVERLAP * CHARS_PER_TOKEN

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_chars,
        chunk_overlap=overlap_chars,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    ticker = metadata.get("ticker", "UNK")
    fy = metadata.get("fiscal_year", "0")
    form_tag = "q" if metadata.get("filing_type", "10-K") == "10-Q" else "k"

    chunks = []
    for i, segment in enumerate(splitter.split_text(text)):
        segment = segment.strip()
        if len(segment) < 50:
            continue
        if _is_boilerplate(segment):
            continue
        chunk_id = f"{ticker}_{fy}_{form_tag}_{i}"
        chunks.append({**metadata, "section": _SECTION, "chunk_id": chunk_id, "text": segment})
    return chunks


def run_ingestion(force: bool = False) -> None:
    if not force and FAISS_INDEX_PATH.exists() and CHUNK_META_PATH.exists() and CHUNKS_PATH.exists():
        logger.info("Narrative artifacts exist — skipping rebuild (use --force to override)")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks: list = []

    for ticker, info in COMPANIES.items():
        cik = info["cik"]
        company_name = info["name"]

        logger.info(f"Fetching submissions: {ticker} (CIK {cik})")
        submissions = _fetch_submissions(cik)
        time.sleep(EDGAR_RATE_LIMIT_DELAY)

        filings = _find_target_filings(submissions, NARRATIVE_TARGET_FYS)
        form_counts = {}
        for f in filings:
            fp = "10-K" if f["form"] in ("10-K", "10-K/A") else "10-Q"
            form_counts[fp] = form_counts.get(fp, 0) + 1
        logger.info(f"{ticker}: {len(filings)} filings found — {form_counts}")

        for filing in filings:
            fy = filing["fiscal_year"]
            form = filing["form"]
            accession = filing["accession_nodashes"]
            primary_doc = filing["primary_doc"]
            period_end = filing["period_end"]

            form_suffix = "10Q" if form == "10-Q" else "10K"
            cache_path = FILINGS_DIR / f"{ticker}_{fy}_{form_suffix}.html"

            if cache_path.exists():
                logger.info(f"{ticker} FY{fy} {form}: loading from cache")
                html = cache_path.read_text(encoding="utf-8", errors="replace")
            else:
                url = _build_filing_url(cik, accession, primary_doc)
                logger.info(f"{ticker} FY{fy} {form}: downloading {url}")
                try:
                    html = _fetch_html(url)
                    cache_path.write_text(html, encoding="utf-8", errors="replace")
                    time.sleep(EDGAR_RATE_LIMIT_DELAY)
                except Exception as exc:
                    logger.error(f"{ticker} FY{fy} {form}: download failed — {exc}")
                    continue

            mda = _extract_mda(html, form=form)
            if not mda:
                logger.warning(f"{ticker} FY{fy} {form}: empty MD&A — skipping")
                continue

            logger.info(f"{ticker} FY{fy} {form}: {len(mda):,} chars extracted")

            meta = {
                "ticker": ticker,
                "company_name": company_name,
                "period_end": str(period_end),
                "fiscal_year": fy,
                "filing_type": filing["form"],
                "accession_number": filing["accession_formatted"],
            }

            chunks = _chunk_text(mda, meta)
            logger.info(f"{ticker} FY{fy} {form}: {len(chunks)} chunks")
            all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError("No chunks produced — check MD&A extraction and filing fetches")

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, default=str) + "\n")
    logger.info(f"Wrote {len(all_chunks)} chunks → {CHUNKS_PATH}")

    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [c["text"] for c in all_chunks]
    logger.info(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(FAISS_INDEX_PATH))
    logger.info(f"FAISS index: {index.ntotal} vectors, dim={dim} → {FAISS_INDEX_PATH}")

    with open(CHUNK_META_PATH, "wb") as f:
        pickle.dump(all_chunks, f)
    logger.info(f"Chunk metadata → {CHUNK_META_PATH}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest MD&A narrative text from SEC 10-K and 10-Q filings")
    parser.add_argument("--force", action="store_true", help="Rebuild even if artifacts exist")
    args = parser.parse_args()
    run_ingestion(force=args.force)

import sys
import warnings
from pathlib import Path
from bs4 import XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

sys.path.insert(0, str(Path(__file__).parent.parent))
from ingestion.narrative import _extract_mda

FILINGS_DIR = Path(__file__).parent.parent / "data" / "filings"

cases = [
    ("MSFT", 2022, "MSFT_2022.html", "10-K"),
    ("MSFT", 2023, "MSFT_2023.html", "10-K"),
    ("MSFT", 2024, "MSFT_2024.html", "10-K"),
    ("AMZN", 2022, "AMZN_2022.html", "10-K"),
    ("AMZN", 2023, "AMZN_2023.html", "10-K"),
    ("AMZN", 2024, "AMZN_2024.html", "10-K"),
    ("GOOGL", 2022, "GOOGL_2022.html", "10-K"),
    ("GOOGL", 2023, "GOOGL_2023.html", "10-K"),
    ("GOOGL", 2024, "GOOGL_2024.html", "10-K"),
]

print("MD&A extraction summary")
print("-" * 70)
ok = True
for ticker, fy, fname, form in cases:
    path = FILINGS_DIR / fname
    html = path.read_text(encoding="utf-8", errors="replace")
    mda = _extract_mda(html, form=form)
    chars = len(mda)
    start_ok = "ITEM 7" in mda[:150].upper() or "MANAGEMENT" in mda[:200].upper()
    status = "OK" if (chars >= 5000 and start_ok) else "WARN"
    if status == "WARN":
        ok = False
    print(f"{status}  {ticker} {fy}: {chars:,} chars  |  {repr(mda[:80])}")

print()
print("All OK" if ok else "WARNINGS — review above")

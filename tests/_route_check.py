import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from synthesis.engine import _classify_route

cases = [
    ("what is amazon", "narrative"),
    ("what was amazon revenue", "xbrl"),
    ("what is microsoft", "narrative"),
    ("why did margins improve", "narrative"),
    ("revenue 2024", "xbrl"),
    ("compare the companies", "xbrl"),
    ("how did revenue growth explain margins", "hybrid"),
]
for query, expected in cases:
    got = _classify_route(query)
    mark = "OK  " if got == expected else "FAIL"
    print(f"{mark}: '{query}' -> {got} (expected {expected})")

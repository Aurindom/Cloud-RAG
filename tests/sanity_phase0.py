"""Phase 0 sanity test — verifies environment, config loading, and folder structure."""
import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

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


print("\n=== Phase 0 Sanity Test ===\n")

# 1. Required packages importable
try:
    import streamlit, faiss, langchain, langchain_anthropic
    import rank_bm25, sentence_transformers, pandas, pyarrow
    import requests, bs4, plotly, dotenv, yaml
    check("All required packages importable", True)
except ImportError as e:
    check(f"All required packages importable ({e})", False)

# 2. Config files exist
for fname in ["companies.yaml", "settings.yaml", ".env.example", ".env"]:
    check(f"Config file exists: {fname}", (BASE_DIR / fname).exists())

# 3. Config loads without error and no hardcoded values remain
try:
    import config
    check("config.py loads without error", True)
    check("COMPANIES populated from YAML", bool(config.COMPANIES))
    check("XBRL_CONCEPTS populated from YAML", bool(config.XBRL_CONCEPTS))
    check("HAIKU_MODEL loaded from settings.yaml", bool(config.HAIKU_MODEL))
    check("SONNET_MODEL loaded from settings.yaml", bool(config.SONNET_MODEL))
    check("EDGAR_HEADERS has User-Agent", "User-Agent" in config.EDGAR_HEADERS)
    check("CHUNK_SIZE loaded from settings.yaml", isinstance(config.CHUNK_SIZE, int))
    check("MATERIAL_DELTA_THRESHOLD loaded", isinstance(config.MATERIAL_DELTA_THRESHOLD, float))
except Exception as e:
    check(f"config.py loads without error ({e})", False)

# 4. Folder structure
for folder in ["ingestion", "metrics", "retrieval", "evaluation", "data/filings"]:
    check(f"Folder exists: {folder}", (BASE_DIR / folder).exists())

for pkg in ["ingestion", "metrics", "retrieval", "evaluation"]:
    check(f"__init__.py present: {pkg}", (BASE_DIR / pkg / "__init__.py").exists())

# 5. No hardcoded values in config.py
config_src = (BASE_DIR / "config.py").read_text(encoding="utf-8")
hardcoded_checks = [
    ("No hardcoded CIK in config.py", "0000789019" not in config_src),
    ("No hardcoded email in config.py", "aurindommahanti" not in config_src),
    ("No hardcoded model ID in config.py", "claude-sonnet" not in config_src),
]
for label, cond in hardcoded_checks:
    check(label, cond)

# 6. app.py runnable as module (syntax check)
try:
    import ast
    ast.parse((BASE_DIR / "app.py").read_text(encoding="utf-8"))
    check("app.py passes syntax check", True)
except SyntaxError as e:
    check(f"app.py passes syntax check ({e})", False)

# 7. ANTHROPIC_API_KEY set (warn only — not fatal)
check(
    "ANTHROPIC_API_KEY set in .env",
    bool(os.environ.get("ANTHROPIC_API_KEY")),
    fatal=False,
)

print(f"\n{'='*30}")
if errors:
    print(f"RESULT: {len(errors)} check(s) FAILED — fix before Phase 1.")
    sys.exit(1)
else:
    print("RESULT: All checks passed. Phase 0 complete.")

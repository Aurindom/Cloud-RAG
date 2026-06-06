import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from retrieval.pipeline import retrieve

print("=== Retrieval Live Test ===\n")

r = retrieve("AWS operating income improvement", ticker="AMZN", fiscal_year=2024)
print(f"Query: AWS operating income | AMZN 2024")
print(f"Chunks: {len(r['chunks'])}")
for i, (c, s) in enumerate(zip(r["chunks"], r["rrf_scores"])):
    print(f"  [{i+1}] {c['ticker']} FY{c['fiscal_year']} rrf={s:.4f}  {c['text'][:90]}")

print()
r2 = retrieve("operating margin expansion cloud revenue", top_k=5)
print(f"Query: operating margin cloud | no filter")
print(f"Chunks: {len(r2['chunks'])}")
for i, (c, s) in enumerate(zip(r2["chunks"], r2["rrf_scores"])):
    print(f"  [{i+1}] {c['ticker']} FY{c['fiscal_year']} rrf={s:.4f}  {c['text'][:90]}")

print()
r3 = retrieve("Microsoft cloud strategy Azure revenue FY2024", ticker="MSFT", fiscal_year=2024)
print(f"Query: MSFT Azure cloud | MSFT 2024")
print(f"Chunks: {len(r3['chunks'])}")
for i, (c, s) in enumerate(zip(r3["chunks"], r3["rrf_scores"])):
    print(f"  [{i+1}] {c['ticker']} FY{c['fiscal_year']} rrf={s:.4f}  {c['text'][:90]}")

print("\n=== Done ===")

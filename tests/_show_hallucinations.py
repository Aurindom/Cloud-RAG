import json
from pathlib import Path

data = json.loads(Path("data/eval_results.json").read_text())
hallucs = [r for r in data["questions"] if r.get("hallucination") is True]
print(f"Hallucinations: {len(hallucs)}")
for h in hallucs:
    print()
    print(f"  ID: {h['id']}  metric: {h.get('key_metric')}  expected: {h.get('expected_value')}")
    print(f"  Q: {h['question']}")
    ans = str(h.get("answer", ""))[:400]
    print(f"  A: {ans}")

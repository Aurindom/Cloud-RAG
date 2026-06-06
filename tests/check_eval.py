import json

with open("data/eval_results.json") as f:
    data = json.load(f)

s = data["summary"]
print("Categories:")
for cat, info in s["categories"].items():
    acc = info["route_accuracy"] * 100
    print(f"  {cat}: {info['count']} questions  route_accuracy={acc:.0f}%")

print()
print("Misrouted questions:")
for q in data["questions"]:
    if not q["route_correct"]:
        print(f"  [{q['id']}] expected={q['expected_route']} got={q['actual_route']} | {q['question'][:90]}")

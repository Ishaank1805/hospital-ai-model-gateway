"""Audit attribution and replay selective OCR without re-running inference."""
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

root = Path.home() / "tah"
if not Path.cwd().resolve().is_relative_to(root.resolve()):
    raise RuntimeError("Expected Ada project directory")
parent = "033e8d35-db04-465d-b50f-b62b5bd51be8"
run, = (root / "engine/runs" / parent).rglob("evidence-replay.jsonl")
records = [json.loads(line) for line in run.read_text().splitlines()]
directory = root / "datasets/medcta"
evidence = {}
metadata = {}
for offset in (0, 100):
    for prefix, store in (("evidence", evidence), ("metadata", metadata)):
        rows = json.loads((directory / f"{prefix}-{offset}.json").read_bytes())
        store.update({row["id"]: row for row in rows})
counts = Counter()
for row in evidence.values():
    names_by_id = {}
    for event in json.loads(row["trajectory"]):
        if event.get("role") == "assistant":
            for call in event.get("tool_calls") or ():
                if call.get("id"):
                    names_by_id[call["id"]] = call.get("function", {}).get("name")
        if event.get("role") == "tool":
            name = event.get("name") or names_by_id.get(event.get("tool_call_id"))
            counts["named_or_linked" if name else "requires_order_fallback"] += 1
            name = name or ""
            if name and name not in metadata[row["id"]]["tool_chain"].split(" -> "):
                counts["not_listed_in_reference_chain"] += 1

if len(records) != 104 or len({row["id"] for row in records}) != 104:
    raise ValueError("Unexpected parent replay cohort")
baseline = [int(row["scores"]["vision"]) for row in records]
delta = [int(row["scores"]["both"]) - value for row, value in zip(records, baseline)]
words = [set(re.findall(r"[a-z]+", evidence[row["id"]]["question"].lower())) for row in records]
signals = set("measure measurement labels label text reading read value values numbers numeric chart graph table printed".split())
query_scores = [len(tokens & signals) for tokens in words]
quota = len(records) // 4
print(json.dumps({"source": parent, "items": len(records), "tool_attribution": counts,
                  "quota": quota, "positive_items": delta.count(1), "negative_items": delta.count(-1),
                  "vision_accuracy_proxy": statistics.mean(baseline)}))
for name, key in (("question_keywords", query_scores), ("oracle", delta)):
    chosen = set(sorted(range(len(records)), key=lambda i: -key[i])[:quota])
    observed = [value if i in chosen else 0 for i, value in enumerate(delta)]
    rng = random.Random(762)
    estimates = sorted(statistics.mean(rng.choices(observed, k=len(observed))) for _ in range(4000))
    print(json.dumps({"policy": name, "gain": statistics.mean(observed), "rescues": observed.count(1),
                      "regressions": observed.count(-1), "paired_95ci": [estimates[100], estimates[3899]]}))
rng = random.Random(318)
random_gains = sorted(sum(delta[i] for i in rng.sample(range(len(delta)), quota)) / len(delta)
                      for _ in range(4000))
print(json.dumps({"policy": "random", "expected_gain": statistics.mean(random_gains),
                  "random_allocation_95pct_range": [random_gains[100], random_gains[3899]]}))

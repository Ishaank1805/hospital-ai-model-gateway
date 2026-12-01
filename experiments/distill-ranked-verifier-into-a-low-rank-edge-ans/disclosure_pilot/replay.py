import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.home() / "tah/engine/runs"
PROBE = "24a8c807-051b-42e6-bc11-7429999ddcf2"
RANK = "6327496d-e541-42f0-9f2b-e3e1409773c7"
with gzip.open("cohort.jsonl.gz", "rt") as stream:
    cases = [json.loads(line) for line in stream]
assert len(cases) == len({c["patient_id"] for c in cases}) == 240
test = [c for c in cases if c["split"] == "evaluation"]
assert len(test) == 120

def load(run, role, arms):
    path = ROOT / run / "repo/disclosure_pilot" / f"{role}.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    indexed = {(row["id"], row["arm"]): row for row in rows}
    assert len(rows) == len(indexed) and set(indexed) == {
        (case["id"], arm) for case in cases for arm in arms
    }
    print(json.dumps({"source": run, "role": role, "sha256": hashlib.sha256(raw).hexdigest()}))
    return [[indexed[case["id"], arm] for case in test] for arm in arms]

edge, = load(PROBE, "edge", ["full"])
prefix, ranked, excerpt = load(RANK, "cloud", ["full", "ranked", "excerpt"])
logits = np.asarray([row["logits"] for row in edge])
gold = np.array([next("ABCDE".index(line[0]) for line in case["options"].splitlines()
                      if line[3:] == case["correct"]) for case in test])
edge_choice, prefix_choice, ranked_choice, excerpt_choice = [
    np.asarray([np.argmax(row["logits"]) for row in arm]) for arm in (edge, prefix, ranked, excerpt)
]
disagrees = edge_choice != excerpt_choice
sorted_scores = np.sort(logits, axis=1)
order = np.argsort(sorted_scores[:, -1] - sorted_scores[:, -2], kind="stable")
draws = np.random.default_rng(403).integers(0, len(test), size=(5000, len(test)))

def summarize(policy, pred, base, excerpt_mask, fallback_mask, rows):
    correct = pred == gold
    delta = correct.astype(float) - (base == gold)
    selected = [(row, mask) for row, mask in ((excerpt, excerpt_mask), (rows, fallback_mask))]
    print(json.dumps({"policy": policy, "accuracy": correct.mean(), "gain_vs_prefix_router": delta.mean(),
                      "paired_95ci": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                      "cloud_calls": int(excerpt_mask.sum() + fallback_mask.sum()),
                      "chart_bytes": sum(row["chart_bytes"] for arm, mask in selected
                                         for row, use in zip(arm, mask) if use),
                      "edge_rescues": int((correct & (edge_choice != gold)).sum()),
                      "edge_regressions": int((~correct & (edge_choice == gold)).sum())}))

for quota in (30, 60, 120):
    print(json.dumps({"excerpt_quota": quota, "items": len(test)}))
    gate = np.zeros(len(test), dtype=bool)
    gate[order[:quota]] = True
    fallback = gate & disagrees
    base = np.where(fallback, prefix_choice, edge_choice)
    summarize("prefix_router", base, base, gate, fallback, prefix)
    summarize("ranked_router", np.where(fallback, ranked_choice, edge_choice), base, gate, fallback, ranked)
    summarize("direct_ranked_same_items", np.where(gate, ranked_choice, edge_choice),
              base, np.zeros_like(gate), gate, ranked)
    budget = sum(row["chart_bytes"] for row, use in zip(excerpt, gate) if use)
    budget += sum(row["chart_bytes"] for row, use in zip(prefix, fallback) if use)
    direct = np.zeros_like(gate)
    for i in order:
        charge = ranked[i]["chart_bytes"]
        if charge <= budget:
            budget -= charge
            direct[i] = True
    summarize("direct_ranked_at_prefix_byte_budget", np.where(direct, ranked_choice, edge_choice),
              base, np.zeros_like(gate), direct, ranked)

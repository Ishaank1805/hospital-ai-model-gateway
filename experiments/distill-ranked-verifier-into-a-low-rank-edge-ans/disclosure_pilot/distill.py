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
    return [[indexed[case["id"], arm] for case in cases] for arm in arms]

edge, = load(PROBE, "edge", ["full"])
_, teacher, _ = load(RANK, "cloud", ["full", "ranked", "excerpt"])
dev = np.array([c["split"] == "development" for c in cases])
assert dev.sum() == (~dev).sum() == 120
gold = np.array([next("ABCDE".index(line[0]) for line in c["options"].splitlines()
                      if line[3:] == c["correct"]) for c in cases])

def center(values):
    return values - values.mean(axis=1, keepdims=True)

base = center(np.asarray([r["logits"] for r in edge]))
cloud = center(np.asarray([r["logits"] for r in teacher]))
hidden = np.asarray([r["hidden"][-1] for r in edge])
assert all(np.isfinite(a).all() for a in (base, cloud, hidden))
rng = np.random.default_rng(403)
shuffled = cloud[dev][rng.permutation(dev.sum())]
draws = rng.integers(0, (~dev).sum(), size=(5000, (~dev).sum()))
base_correct = base[~dev].argmax(axis=1) == gold[~dev]

def report(arm, scores):
    prediction = scores.argmax(axis=1)
    correct = prediction == gold[~dev]
    delta = correct.astype(float) - base_correct
    print(json.dumps({"arm": arm, "accuracy": correct.mean(),
                      "teacher_agreement": (prediction == cloud[~dev].argmax(axis=1)).mean(),
                      "gain_vs_frozen": delta.mean(),
                      "paired_95ci": np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist()}))

def residual(features, target, rank):
    canonical = (features - features[dev].mean(axis=0))
    canonical /= np.maximum(features[dev].std(axis=0), 1e-4) * np.sqrt(features.shape[1])
    train = canonical[dev]
    bias = target.mean(axis=0)
    weight = train.T @ np.linalg.solve(train @ train.T + .1 * np.eye(len(train)), target - bias)
    if rank is not None:
        u, s, vt = np.linalg.svd(weight, full_matrices=False)
        weight = (u[:, :rank] * s[:rank]) @ vt[:rank]
    return base[~dev] + canonical[~dev] @ weight + bias

print(json.dumps({"development": int(dev.sum()), "evaluation": int((~dev).sum()), "ridge_penalty": .1}))
report("frozen_edge", base[~dev])
report("offline_teacher_reference", cloud[~dev])
report("teacher_bias_only", base[~dev] + (cloud-base)[dev].mean(axis=0))
report("edge_logits_teacher_ridge", residual(base, (cloud-base)[dev], None))
for rank in (1, 2, None):
    report(f"teacher_residual_rank_{rank}", residual(hidden, (cloud-base)[dev], rank))
report("shuffled_teacher_rank_2", residual(hidden, shuffled-base[dev], 2))
label_logits = center(np.eye(5)[gold[dev]]) * np.median(np.ptp(base[dev],axis=1))
report("gold_supervised_rank_2", residual(hidden, label_logits-base[dev], 2))

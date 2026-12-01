"""Replay specialist-call allocation using completed Ada runs."""
import json
from pathlib import Path

import numpy as np

from longhealth_headroom import paired_gain

ROOT = Path.home() / "tah" / "engine" / "runs"


def load(run, filename):
    path, = (ROOT / run).rglob(filename)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate case IDs in {path}")
    return indexed


def main():
    evidence = load("b21548c8-9788-44a1-b9a8-acba08fc9a87", "routing-options_and_tails.jsonl")
    verifier = load("3db73776-0312-4e80-8f56-237cf41f9c31", "adjudication.jsonl")
    if set(evidence) != set(verifier):
        raise ValueError("Cohort mismatch")
    ids = sorted(evidence)
    rows = [evidence[key] for key in ids]
    for key, row in zip(ids, rows):
        control = verifier[key]
        if (row["gold"], row["patient"], row["predictions"]["accept"]) != (
            control["gold"], control["patient"], control["predictions"]["fixed_1_5b"]
        ):
            raise ValueError(f"Case mismatch for {key}")
    base = np.array([row["correct"]["accept"] for row in rows], dtype=int)
    verify = np.array([verifier[key]["predictions"]["always_mediphi"] == verifier[key]["gold"]
                       for key in ids], dtype=int)
    gain = verify - base
    margin = np.array([row["features"]["margin"] for row in rows])
    policies = {"fixed_1_5b": base, "always_mediphi": verify}
    rng = np.random.default_rng(71)
    for gate, comparator in (("model_disagreement", "escalate"), ("context_disagreement", "retrieve")):
        selected = np.array([row["predictions"]["accept"] != row["predictions"][comparator] for row in rows])
        quota = int(selected.sum())
        conf = np.argsort(margin, kind="stable")[:quota]
        oracle = np.argsort(-gain, kind="stable")[:quota]
        policies[gate] = base + gain * selected
        for name, chosen in (("confidence", conf), ("oracle", oracle)):
            result = base.copy()
            result[chosen] = verify[chosen]
            policies[f"{gate}_{name}"] = result
        random_draws = np.array([gain[rng.choice(len(rows), quota, replace=False)].mean()
                                 for _ in range(4000)]) * quota / len(rows)
        delta = policies[gate] - policies[f"{gate}_confidence"]
        paired = {}
        for row, value in zip(rows, delta):
            paired.setdefault(row["patient"], []).append(int(value))
        print(json.dumps({
            "gate": gate, "items": len(rows), "verifier_calls": quota,
            "accuracy": float(policies[gate].mean()),
            "confidence_accuracy": float(policies[f"{gate}_confidence"].mean()),
            "versus_confidence": paired_gain(list(paired.values())),
            "random_expected_accuracy": float(base.mean() + random_draws.mean()),
            "random_allocation_95pct_range": (base.mean() + np.quantile(random_draws, [.025, .975])).tolist(),
            "oracle_accuracy": float(policies[f"{gate}_oracle"].mean()),
            "reroutes_rescued": int((gain[selected] > 0).sum()),
            "reroutes_regressed": int((gain[selected] < 0).sum()),
            "upstream_calls_per_item": {"gate": 2, "confidence": 1, "random": 1},
        }), flush=True)


if __name__ == "__main__":
    main()

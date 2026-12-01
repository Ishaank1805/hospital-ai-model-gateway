"""Evaluate abstention on held-out patients with cached model predictions."""
import json
from pathlib import Path

import numpy as np

from longhealth_headroom import paired_gain

ROOT = Path.home() / "tah" / "engine" / "runs"


def load_gold(ids):
    source = ROOT / "b21548c8-9788-44a1-b9a8-acba08fc9a87"
    path, = source.rglob("routing-options_and_tails.jsonl")
    gold = {row["id"]: "ABCDE".index(row["gold"]) for row in map(json.loads, path.read_text().splitlines())}
    if set(ids) != set(gold) or len(ids) != len(gold):
        raise ValueError("Timing and retrieval cohort mismatch")
    return np.array([gold[key] for key in ids])


def crossfit(scores, correctness, patients, groups):
    calibrated = np.empty(len(scores))
    for patient in np.unique(patients):
        test = patients == patient
        for group in np.unique(groups[test]):
            train = (~test) & (groups == group)
            query = test & (groups == group)
            if not train.any():
                train = ~test
            edges = np.unique(np.quantile(scores[train], [.25, .5, .75]))
            bins = np.searchsorted(edges, scores, side="right")
            for bucket in np.unique(bins[query]):
                subset = train & (bins == bucket)
                calibrated[query & (bins == bucket)] = (
                    correctness[subset].sum() + 5 * correctness[train].mean()) / (subset.sum() + 5)
    return calibrated


def main():
    source = ROOT / "5d73fc61-8296-4993-ad81-eb664c448281"
    path, = source.rglob("cascade-forward-costs.npz")
    with np.load(path) as data:
        ids = data["ids"]
        small, second, specialist = (data[role] for role in ("small", "second", "specialist"))
    patients = np.array([key.split(":", 1)[0] for key in ids])
    gold = load_gold(ids)
    n = len(ids)
    selected = np.argsort(small[:, 1], kind="stable")[:n // 2]
    inspected = np.zeros(n, dtype=bool)
    inspected[selected] = True
    switched = inspected & (small[:, 0] != second[:, 0])
    cascade = np.where(switched[:, None], specialist, small)
    source_group = switched.astype(int)
    workflow = inspected.astype(int) + source_group
    zeros = np.zeros(n, dtype=int)
    arms = {
        "small_margin": (small, zeros, small[:, 2].sum()),
        "mediphi_margin": (specialist, zeros, specialist[:, 2].sum()),
        "cascade_margin": (cascade, source_group, small[:, 2].sum() + second[inspected, 2].sum()
                           + specialist[switched, 2].sum()),
        "cascade_with_agreement": (cascade, workflow, small[:, 2].sum() + second[inspected, 2].sum()
                                   + specialist[switched, 2].sum()),
    }
    for coverage in (.5, .75, .9):
        count = round(n * coverage)
        outcomes = {}
        for name, (values, groups, cost) in arms.items():
            correct = values[:, 0] == gold
            fit = crossfit(values[:, 1], correct, patients, groups)
            # Margins break calibration-bin ties. Only the coverage cutoff uses the full cohort.
            chosen = np.lexsort((-values[:, 1], -fit))[:count]
            errors = np.zeros(n, dtype=int)
            errors[chosen] = ~correct[chosen]
            outcomes[name] = errors
            print(json.dumps({"coverage": coverage, "policy": name, "answers": count,
                              "errors": int(errors.sum()), "error_rate_when_answered": float(errors.sum() / count),
                              "correct_per_item": float((count - errors.sum()) / n),
                              "total_warm_replay_seconds": float(cost)}), flush=True)
        for reference in ("mediphi_margin", "cascade_margin"):
            delta = outcomes[reference] - outcomes["cascade_with_agreement"]
            grouped = [delta[patients == p].tolist() for p in np.unique(patients)]
            print(json.dumps({"coverage": coverage, "comparison": f"agreement vs {reference}",
                              "errors_avoided_per_item": paired_gain(grouped)}), flush=True)


if __name__ == "__main__":
    main()

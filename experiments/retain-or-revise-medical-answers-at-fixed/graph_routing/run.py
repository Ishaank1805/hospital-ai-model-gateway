"""Replay rationale budget selection on held-out MedMCQA questions."""
import json
import os
import sys
from pathlib import Path

ROOT = Path.home() / "tah" / "engine" / "runs"
BUDGETS = (0, 48, 96, 192)
NAMES = ("Qwen2.5-3B-Instruct", "MediPhi-Instruct", "MediPhi-MedWiki")


def load(run, model):
    path, = (ROOT / run).rglob(f"rationale-budget-{model}.jsonl")
    rows = list(map(json.loads, path.read_text().splitlines()))
    ids = [row["id"] for row in rows]
    if len(ids) != 240 or len(set(ids)) != 240:
        raise ValueError(f"Expected 240 unique rows for {model}")
    fields = ("direct", "rationale_48", "rationale_96", "rationale_192")
    return ids, [[row["correct"][field] for field in fields] for row in rows], [row["margin"] for row in rows], [row["predictions"]["direct"] != row["predictions"]["rationale_48"] for row in rows]


def main():
    import numpy as np

    source = ("7526b8d8-e33b-49fa-b6a8-fe92c773b9f7",) + ("354a6e0b-1ae5-4603-9abd-d314f515b821",) * 2
    records = [load(run, model) for run, model in zip(source, NAMES)]
    if any(ids != records[0][0] for ids, _, _, _ in records):
        raise ValueError("Question order differs between readers")
    correct = np.array([rows for _, rows, _, _ in records], dtype=int)
    direct, revised = correct[:, :, 0], correct[:, :, 1]
    gain = revised - direct
    retained = revised.copy()
    for test in np.array_split(np.random.default_rng(71).permutation(240), 5):
        train = np.setdiff1d(np.arange(240), test)
        for model, (_, _, margin, changed) in enumerate(records):
            margin = np.array(margin)
            changed = np.array(changed)
            eligible = train[changed[train]]
            if not len(eligible):
                continue
            buckets = np.searchsorted(np.quantile(margin[eligible], [.33, .67]), margin, side="right")
            prior = gain[model, eligible].mean()
            for bucket in range(3):
                group = eligible[buckets[eligible] == bucket]
                estimate = (gain[model, group].sum() + 5 * prior) / (len(group) + 5)
                if estimate < 0:
                    use_direct = test[changed[test] & (buckets[test] == bucket)]
                    retained[model, use_direct] = direct[model, use_direct]
    outcomes = {"direct": direct, "fixed_48": revised, "retain_or_revise": retained,
                "oracle": np.maximum(direct, revised)}
    draws = np.random.default_rng(762).integers(240, size=(4000, 240))
    for policy, values in outcomes.items():
        delta = (values - outcomes["fixed_48"]).mean(axis=0)
        print(json.dumps({"policy": policy, "accuracy_by_model": dict(zip(NAMES, values.mean(axis=1))),
                          "mean_accuracy": float(values.mean()), "gain_vs_fixed_48": float(delta.mean()),
                          "paired_95ci": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}), flush=True)


if __name__ == "__main__":
    project = ROOT.parent.parent
    if not Path.cwd().resolve().is_relative_to(project.resolve()):
        raise RuntimeError("Run this replay from the Ada project directory")
    if "--worker" not in sys.argv:
        python = project / ".venv-crossed/bin/python"
        os.execv(python, [str(python), "-B", __file__, "--worker"])
    main()

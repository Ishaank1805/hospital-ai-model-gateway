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
    return ids, [[row["correct"][field] for field in fields] for row in rows], [row["margin"] for row in rows]


def main():
    import numpy as np

    source = ("7526b8d8-e33b-49fa-b6a8-fe92c773b9f7",) + ("354a6e0b-1ae5-4603-9abd-d314f515b821",) * 2
    records = [load(run, model) for run, model in zip(source, NAMES)]
    if any(ids != records[0][0] for ids, _, _ in records):
        raise ValueError("Question order differs between readers")
    correct = np.array([rows for _, rows, _ in records], dtype=int)
    base = correct[:, :, 0]
    hindsight = base.copy()
    folds = np.array_split(np.random.default_rng(71).permutation(240), 5)
    for model, name in enumerate(NAMES):
        for i, cap in enumerate(BUDGETS[1:], 1):
            delta = correct[model, :, i] - base[model]
            print(json.dumps({"model": name, "cap": cap, "rescues": int((delta > 0).sum()),
                              "regressions": int((delta < 0).sum())}), flush=True)
        for fold in folds:
            gain = correct[model, fold, 2] - base[model, fold]
            selected = fold[np.argsort(-gain, kind="stable")[:len(fold) // 2]]
            hindsight[model, selected] = correct[model, selected, 2]
    outcomes = {"direct": base, "fixed_48": correct[:, :, 1], "oracle_half_96": hindsight}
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

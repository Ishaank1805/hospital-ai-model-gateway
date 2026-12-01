"""Retrospective complementarity screen, using the original substring scorer."""
import hashlib
import itertools
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = "479922279ce8fa528fe2cd87d854c6a2f8365d21"
URL = f"https://raw.githubusercontent.com/kbressem/LongHealth/{SOURCE}/data/benchmark_v5.json"
DIGEST = "82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45"
ABSENT = "Question cannot be answered with provided documents"
ACTIONS = ("local", "whole", "cut", "facts", "decompose")
CHOICE = re.compile(r"correct answer is\s*:?\s*\(?\s*([A-F])\b", re.I)


def read_answers(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    answers = {record["id"]: record["text"] for record in records}
    if len(records) != len(answers):
        raise ValueError(f"Duplicate item IDs in {path}")
    return answers


def paired_gain(values_by_patient):
    rng = random.Random(20261118)
    counts = [(sum(values), len(values)) for values in values_by_patient]
    estimates = []
    for _ in range(2000):
        sample = rng.choices(counts, k=len(counts))
        estimates.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    estimates.sort()
    return {
        "gain": sum(total for total, _ in counts) / sum(n for _, n in counts),
        "patient_bootstrap_95ci": [estimates[50], estimates[1949]],
    }


def score(benchmark, answers, task, strict):
    grouped = []
    seen = set()
    for patient, chart in sorted(benchmark.items()):
        cases = []
        for question in chart["questions"]:
            item_id = f"{task}:{patient}:{question['No']}"
            seen.add(item_id)
            gold = question["correct"] if task == "T1" else ABSENT
            labels = [letter.upper() for letter in "abcde" if question["answer_" + letter] == gold]
            gold_label = "F" if task == "T3" else labels[0] if len(labels) == 1 else None
            if strict and gold_label is None:
                continue
            cases.append({
                action: (CHOICE.findall(answers[action][item_id]) == [gold_label]
                         if strict else gold in answers[action][item_id])
                for action in ACTIONS
            })
        grouped.append(cases)

    for action, rows in answers.items():
        if {key for key in rows if key.startswith(task + ":")} != seen:
            raise ValueError(f"{action} has an unexpected set of {task} IDs")
    cases = list(itertools.chain.from_iterable(grouped))
    n = len(cases)
    print(json.dumps({
        "task": task, "strict_choice": strict, "items": n, "patients": len(grouped),
        "fixed_accuracy": {action: sum(row[action] for row in cases) / n for action in ACTIONS},
        "paired_against_cut": {
            action: {
                "rescue": sum(row[action] and not row["cut"] for row in cases),
                "regression": sum(row["cut"] and not row[action] for row in cases),
            }
            for action in ACTIONS if action != "cut"
        },
        "oracle_gain_over_cut": {
            name: paired_gain([
                [int(any(row[action] for action in actions)) - int(row["cut"]) for row in patient]
                for patient in grouped
            ])
            for name, actions in {
                "all_actions": ACTIONS,
                "without_whole_chart": ("local", "cut", "facts", "decompose"),
            }.items()
        },
    }), flush=True)


def main():
    print(json.dumps({"snapshot": "c05014f", "benchmark_commit": SOURCE,
                      "oracle": "retrospective, no matched call or disclosure constraint"}), flush=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LongHealth benchmark checksum mismatch")
    benchmark = json.loads(data)
    answers = {action: read_answers(ROOT / "cached" / (action + ".jsonl")) for action in ACTIONS}
    for task in ("T1", "T3"):
        for strict in (False, True):
            score(benchmark, answers, task, strict)


if __name__ == "__main__":
    import os

    project = Path.home() / "tah"
    if not Path.cwd().resolve().is_relative_to(project.resolve()):
        raise RuntimeError("Run this study from the Ada project directory")
    python = project / ".venv-crossed/bin/python"
    env = os.environ | {"HF_HOME": str(project / "hf"), "XDG_CACHE_HOME": str(project / "cache"),
                        "TMPDIR": str(project / "tmp"), "PYTHONDONTWRITEBYTECODE": "1"}
    runner = Path(__file__).with_name("synthetic_hospital_routing.py")
    os.execve(python, [str(python), str(runner)], env)

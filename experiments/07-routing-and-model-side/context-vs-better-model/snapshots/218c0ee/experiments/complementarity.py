"""Describe fixed interventions from frozen external-cohort predictions."""
import json
from collections import Counter
from pathlib import Path

from longhealth_headroom import paired_gain

SOURCES = ("044c88fb-a78b-479d-a793-fc8e27943275", "eda92112-aae0-4c0d-a10e-a54ebc745a31")


def summarize(rows):
    if len({row["patient"] for row in rows}) != len(rows):
        raise ValueError("This audit expects one case per patient")
    counts = Counter()
    for row in rows:
        correct = row["correct"]
        if not correct["accept"]:
            counts[f"repair={int(correct['retrieve'])},swap={int(correct['escalate'])}"] += 1
    return {
        "items": len(rows),
        "fixed_accuracy": {a: sum(row["correct"][a] for row in rows) / len(rows)
                           for a in ("accept", "retrieve", "escalate")},
        "vs_accept": {
            a: {"rescues": sum(row["correct"][a] and not row["correct"]["accept"] for row in rows),
                "regressions": sum(row["correct"]["accept"] and not row["correct"][a] for row in rows),
                **paired_gain([[int(row["correct"][a]) - int(row["correct"]["accept"])] for row in rows])}
            for a in ("retrieve", "escalate")
        },
        "rescue_overlap": dict(counts),
    }


def main():
    root = Path.home() / "tah/engine/runs"
    for source in SOURCES:
        paths = [p for p in root.rglob("synthetic-hospital-outcomes.jsonl") if source in p.parts]
        if len(paths) != 1:
            raise ValueError(f"Expected one frozen file for {source}")
        records = [json.loads(line) for line in paths[0].read_text().splitlines()]
        rows = [row for row in records if row["split"] != "train"]
        print(json.dumps({"source": source, **summarize(rows)}), flush=True)


if __name__ == "__main__":
    main()

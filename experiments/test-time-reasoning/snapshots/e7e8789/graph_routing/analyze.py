"""Summarize graph feasibility and paired accuracy with patient resampling."""
import json
import random
import sys
from pathlib import Path


def main(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    patients = [row["patient"] for row in rows]
    if not rows or len(set(patients)) != len(patients):
        raise ValueError("Pilot analysis expects exactly one case per patient")
    arms = sorted({arm for row in rows for arm in row["arms"]})
    print(json.dumps({"items": len(rows), "valid_graphs": sum(row["graph_valid"] for row in rows)}))
    for arm in arms:
        records = [row["arms"].get(arm, {}) for row in rows]
        costs = [sum(c["input_tokens"] + c["output_tokens"] for c in r.get("calls", []))
                 for r in records]
        times = [sum(c["seconds"] for c in r.get("calls", [])) for r in records]
        if not arm.startswith("direct"):
            costs = [cost + row["planner_cost"]["input_tokens"] + row["planner_cost"]["output_tokens"]
                     for cost, row in zip(costs, rows)]
            times = [seconds + row["planner_cost"]["seconds"] for seconds, row in zip(times, rows)]
        delta = [int(r.get("correct", False)) - int(row["arms"]["direct_strong"].get("correct", False))
                 for r, row in zip(records, rows)]
        rng = random.Random(20261118)
        estimates = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(2000))
        print(json.dumps({
            "arm": arm, "accuracy": sum(bool(r.get("correct")) for r in records)/len(rows),
            "missing_or_invalid": sum("correct" not in r for r in records),
            "mean_tokens_with_planner": sum(costs)/len(rows),
            "mean_inference_seconds_with_planner": sum(times)/len(rows),
            "vs_direct_strong": sum(delta)/len(rows),
            "patient_bootstrap_95ci": [estimates[50], estimates[1949]],
            "timing_limit": "excludes model switching and loading",
        }))


if __name__ == "__main__":
    main(sys.argv[1])

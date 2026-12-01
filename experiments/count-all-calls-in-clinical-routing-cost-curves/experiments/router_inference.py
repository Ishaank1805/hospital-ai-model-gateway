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
    ordering = np.argsort(margin, kind="stable")
    print(json.dumps({"items": len(rows), "base_accuracy": float(base.mean()),
                      "always_mediphi_accuracy": float(verify.mean()),
                      "cost_unit": "one MediPhi call; simulated ratios, no measured latency"}), flush=True)
    with Path("total-cost-policies.jsonl").open("w") as output:
        for comparator in ("escalate", "retrieve"):
            disagree = np.array([row["predictions"]["accept"] != row["predictions"][comparator] for row in rows])
            for coverage in (.25, .5, .75, 1.):
                second_calls = ordering[:int(len(rows) * coverage)]
                specialist_calls = second_calls[disagree[second_calls]]
                routed = base.copy()
                routed[specialist_calls] = verify[specialist_calls]
                for second_price in (.25, .5, 1.):
                    extra_cost = len(second_calls) * second_price + len(specialist_calls)
                    direct_calls = min(len(rows), int(extra_cost))
                    direct = base.copy()
                    direct[ordering[:direct_calls]] = verify[ordering[:direct_calls]]
                    paired = {}
                    for row, value in zip(rows, routed - direct):
                        paired.setdefault(row["patient"], []).append(int(value))
                    result = {"comparator": comparator, "second_price": second_price,
                              "coverage": coverage, "second_calls": len(second_calls),
                              "specialist_calls": len(specialist_calls), "extra_cost": extra_cost,
                              "direct_confidence_calls": direct_calls,
                              "accuracy": float(routed.mean()), "confidence_accuracy": float(direct.mean()),
                              "random_expected_accuracy": float(base.mean() + gain.mean() * direct_calls / len(rows)),
                              "versus_confidence": paired_gain(list(paired.values()))}
                    print(json.dumps(result), flush=True)
                    output.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

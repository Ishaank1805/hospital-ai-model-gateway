"""Budget ceilings allow the policy to preserve its base answer."""
import json
from pathlib import Path

from action_allocation import allocate
from evaluate_router import learned_scores
from longhealth_headroom import paired_gain

SOURCES = ("044c88fb-a78b-479d-a793-fc8e27943275", "eda92112-aae0-4c0d-a10e-a54ebc745a31")


def main():
    root = Path.home() / "tah/engine/runs"
    for source in SOURCES:
        paths = [p for p in root.rglob("synthetic-hospital-outcomes.jsonl") if source in p.parts]
        if len(paths) != 1:
            raise ValueError("Expected one frozen outcome file")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
        train = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] != "train"]
        if {r["patient"] for r in train} & {r["patient"] for r in test}:
            raise ValueError("Patient overlap")
        repair, swap = learned_scores(train, test, ("margin", "entropy", "retrieval_gap", "different_source"))
        # Clipped gains permit zero-score assignments to consume dummy slots.
        # Removing those assignments yields the optimal at-most-quota solution.
        actions = allocate(repair.clip(min=0), swap.clip(min=0), len(test)//4, len(test)//4)
        for i, action in enumerate(actions):
            if (action == "retrieve" and repair[i] <= 0) or (action == "escalate" and swap[i] <= 0):
                actions[i] = "accept"
        differences = [[int(r["correct"][a]) - int(r["correct"]["accept"])] for r, a in zip(test, actions)]
        print(json.dumps({"source": source, "items": len(test),
                          "accuracy": sum(r["correct"][a] for r, a in zip(test, actions))/len(test),
                          "accept_accuracy": sum(r["correct"]["accept"] for r in test)/len(test),
                          "action_counts": {a: actions.count(a) for a in ("accept", "retrieve", "escalate")},
                          "vs_accept": paired_gain(differences)}), flush=True)


if __name__ == "__main__":
    main()

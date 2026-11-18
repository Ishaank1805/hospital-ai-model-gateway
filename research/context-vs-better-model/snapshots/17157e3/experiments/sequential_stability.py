"""Sequential local reread, then budgeted escalation on measured outcomes."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate_router import patient_folds, ridge_predictions
from longhealth_headroom import paired_gain

SOURCE = "a444e7ec-b600-44c0-8bd5-ae4a7b26d1e0"
FIELDS = ("margin", "entropy", "different_source")


def main():
    root = Path.home() / "tah/engine/runs"
    paths = [p for p in root.rglob("routing-outcomes.jsonl") if SOURCE in p.parts]
    if len(paths) != 1:
        raise ValueError("Expected one frozen outcome file")
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    policies = defaultdict(list)
    def features(items):
        return np.asarray([[r["features"][key] for key in FIELDS] +
                           [int(r["predictions"]["accept"] == r["predictions"]["retrieve"])]
                           for r in items])
    for train, test in patient_folds(rows):
        targets = np.asarray([[int(r["correct"][a]) - int(r["correct"]["retrieve"])
                               for a in ("accept", "escalate")] for r in train])
        gains = ridge_predictions(features(train), targets, features(test))
        local_actions = ["accept" if g[0] > 0 else "retrieve" for g in gains]
        escalation_gain = gains[:, 1] - np.maximum(gains[:, 0], 0)
        ranking = np.argsort(-escalation_gain, kind="stable")
        confidence = np.argsort([r["features"]["margin"] for r in test], kind="stable")
        for name, order in (("learned_stability", ranking), ("confidence_after_reread", confidence)):
            selected = set(order[:len(test)//4])
            actions = ["escalate" if i in selected else local_actions[i] for i in range(len(test))]
            policies[name].extend(zip(test, actions))
    reference = {r["id"]: r["correct"][a] for r, a in policies["confidence_after_reread"]}
    for name, decisions in policies.items():
        grouped = defaultdict(list)
        for r, a in decisions:
            grouped[r["patient"]].append(int(r["correct"][a])-int(reference[r["id"]]))
        print(json.dumps({"policy": name, "source": SOURCE, "items": len(rows),
                          "accuracy": sum(r["correct"][a] for r,a in decisions)/len(rows),
                          "local_rereads": len(rows),
                          "escalations": sum(a=="escalate" for _,a in decisions),
                          "vs_equal_cost_confidence": paired_gain(list(grouped.values()))}), flush=True)


if __name__ == "__main__":
    main()

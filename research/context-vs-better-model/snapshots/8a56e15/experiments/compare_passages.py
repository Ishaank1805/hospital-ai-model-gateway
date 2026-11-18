"""Paired comparison of frozen passage policies with unchanged-arm checks."""
import json
from collections import defaultdict
from pathlib import Path
from longhealth_headroom import paired_gain

SOURCES = ("0e4f2e72-c9fd-4c9c-984e-b0434da78454", "a444e7ec-b600-44c0-8bd5-ae4a7b26d1e0")


def main():
    root = Path.home() / "tah/engine/runs"
    data = []
    for source in SOURCES:
        paths = [p for p in root.rglob("routing-outcomes.jsonl") if source in p.parts]
        if len(paths) != 1:
            raise ValueError(f"Expected one completed outcome file for {source}")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
        data.append({r["id"]: r for r in rows})
    old, new = data
    if old.keys() != new.keys():
        raise ValueError("The passage policies have different item sets")
    deltas = defaultdict(list)
    for key in sorted(old):
        if old[key]["gold"] != new[key]["gold"]:
            raise ValueError("Answer label mismatch")
        deltas[new[key]["patient"]].append(int(new[key]["correct"]["retrieve"]) - int(old[key]["correct"]["retrieve"]))
    result = {
        "sources": SOURCES,
        "items": len(old),
        "fixed_retrieval_accuracy": [sum(r["correct"]["retrieve"] for r in rows.values()) / len(rows)
                                     for rows in data],
        "unchanged_arm_prediction_disagreements": {
            a: sum(old[k]["predictions"][a] != new[k]["predictions"][a] for k in old)
            for a in ("accept", "escalate")
        },
        "contrast_minus_ordinary": paired_gain(list(deltas.values())),
    }
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

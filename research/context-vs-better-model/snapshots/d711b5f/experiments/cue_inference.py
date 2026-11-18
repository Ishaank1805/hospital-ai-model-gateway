"""Infer changed cue-free passages and reuse identical prior inputs."""
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import contrast_passages as contrast
from longhealth_headroom import DIGEST, URL, paired_gain
from router_inference import infer

SOURCE = "a444e7ec-b600-44c0-8bd5-ae4a7b26d1e0"


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Benchmark checksum mismatch")
    benchmark = json.loads(raw)
    original = {r["id"]: r for r in contrast.make_cases(benchmark)}
    rank = contrast.rank_passage
    contrast.rank_passage = lambda *args: rank(*args)[:3]
    ablated = {r["id"]: r for r in contrast.make_cases(benchmark)}
    changed = [r for key, r in ablated.items() if r["expanded"] != original[key]["expanded"]]
    root = Path.home() / "tah/engine/runs"
    paths = [p for p in root.rglob("routing-outcomes.jsonl") if SOURCE in p.parts]
    if len(paths) != 1:
        raise ValueError("Expected one cue-enabled outcome file")
    prior = {r["id"]: r for r in (json.loads(line) for line in paths[0].read_text().splitlines())}
    if prior.keys() != original.keys():
        raise ValueError("Prior outcome IDs differ")
    print(json.dumps({"changed_items": len(changed), "total": len(original), "source": SOURCE}), flush=True)
    infer(changed)
    new = {r["id"]: r for r in changed}
    grouped = defaultdict(list)
    total_before = total_after = 0
    for key, row in prior.items():
        before = row["correct"]["retrieve"]
        after = new[key]["correct"]["retrieve"] if key in new else before
        total_before += before
        total_after += after
        grouped[original[key]["patient"]].append(int(before) - int(after))
    with Path("cue-ablation-changed-outcomes.jsonl").open("w") as out:
        for r in changed:
            out.write(json.dumps({k: r[k] for k in ("id", "patient", "gold", "predictions", "correct")}) + "\n")
    print(json.dumps({"with_cues_accuracy": total_before / len(prior),
                      "without_cues_accuracy": total_after / len(prior),
                      "with_minus_without": paired_gain(list(grouped.values()))}), flush=True)


if __name__ == "__main__":
    main()

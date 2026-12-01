"""Measure lightweight tool-selection baselines on MedCTA reference chains."""
import hashlib
import json
import re
import statistics
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

root = Path.home() / "tah"
if not Path.cwd().resolve().is_relative_to(root.resolve()):
    raise RuntimeError("Expected Ada project directory")
directory = root / "datasets" / "medcta"
directory.mkdir(parents=True, exist_ok=True)
rows = []
for offset, count in ((0, 100), (100, 7)):
    path = directory / f"metadata-{offset}.json"
    if not path.exists():
        query = urllib.parse.urlencode({"dataset": "IVUL-KAUST/MedCTA", "config": "default",
                                       "split": "train", "offset": offset, "length": count})
        with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query,
                                    timeout=45) as response:
            raw = response.read(4_000_001)
        if len(raw) > 4_000_000:
            raise ValueError("Unexpected response size")
        subset = [entry["row"] for entry in json.loads(raw)["rows"]]
        if len(subset) != count:
            raise ValueError("Incomplete data response")
        fields = ("id", "question", "modality", "tool_chain", "image_path")
        path.write_text(json.dumps([{key: row[key] for key in fields} for row in subset]))
    raw = path.read_bytes()
    print(json.dumps({"offset": offset, "metadata_sha256": hashlib.sha256(raw).hexdigest()}), flush=True)
    rows.extend(json.loads(raw))
assert len({row["id"] for row in rows}) == 107
chains = [tuple(part.strip() for part in row["tool_chain"].split("->")) for row in rows]
if any(not chain or any(not tool for tool in chain) for chain in chains):
    raise ValueError("Empty reference tool chain")
words = [set(re.findall(r"[a-z0-9]+", row["question"].lower())) for row in rows]
policies = {name: [] for name in ("global", "modality", "text", "text_and_modality")}
for idx, row in enumerate(rows):
    train = [j for j in range(len(rows)) if rows[j]["image_path"] != row["image_path"]]
    same = [j for j in train if rows[j]["modality"] == row["modality"]] or train
    pools = {"global": train, "modality": same}
    for name, pool in (("text", train), ("text_and_modality", same)):
        pools[name] = sorted(pool, key=lambda j: len(words[j] & words[idx]) /
                             max(1, len(words[j] | words[idx])), reverse=True)[:5]
    gold = chains[idx]
    for name, pool in pools.items():
        predicted = Counter(chains[j] for j in pool).most_common(1)[0][0]
        common = set(predicted) & set(gold)
        policies[name].append((predicted[0] == gold[0], predicted == gold,
                               2 * len(common) / (len(set(predicted)) + len(set(gold)))))
print(json.dumps({"items": len(rows), "modalities": Counter(row["modality"] for row in rows),
                  "reference_first_tools": Counter(chain[0] for chain in chains)}), flush=True)
for name, results in policies.items():
    first, exact, f1 = map(statistics.mean, zip(*results))
    print(json.dumps({"policy": name, "first_tool_accuracy": first,
                      "exact_chain_accuracy": exact, "mean_tool_set_f1": f1}), flush=True)

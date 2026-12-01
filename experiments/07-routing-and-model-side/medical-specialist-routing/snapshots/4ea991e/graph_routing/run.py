"""Replay cross-family routing with saved matched-format predictions."""
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

root = Path.home() / "tah"
if not Path.cwd().resolve().is_relative_to(root.resolve()):
    raise RuntimeError("Expected Ada project directory")
source = "2382c13a-8f8e-49a2-b453-9777be724ab5"
artifact, = (root / "engine/runs" / source).rglob("matched-format-outcomes.jsonl")
rows = [json.loads(line) for line in artifact.read_text().splitlines()]
train = [row for row in rows if row["development"]]
test = [row for row in rows if not row["development"]]
if len(train) != 135 or len(test) != 136 or len({row["id"] for row in rows}) != len(rows):
    raise ValueError("Unexpected replay split")
subjects = {}
terms = {}
for offset in (200, 1300, 2400, 3500):
    entry = root / f"datasets/medmcqa/validation-{offset}.json"
    for item in json.loads(entry.read_bytes())["rows"]:
        metadata = item["row"]
        subjects[metadata["id"]] = metadata["subject_name"]
        terms[metadata["id"]] = set(re.findall(r"[a-z]+", metadata["question"].lower()))

models = tuple(train[0]["correct"])
base = max(models, key=lambda name: statistics.mean(row["correct"][name] for row in train))
alternatives = [name for name in models if name != base]
quota = len(test) // 4

def signed(row, name):
    return row["correct"][name] - row["correct"][base]

average = {name: statistics.mean(signed(row, name) for row in train) for name in alternatives}
groups = defaultdict(list)
for row in train:
    groups[subjects[row["id"]]].append(row)

def rank(row, name):
    group = groups[subjects[row["id"]]]
    return (sum(signed(sample, name) for sample in group) + 10 * average[name]) / (len(group) + 10)

fixed = statistics.mean(row["correct"][base] for row in test)
print(json.dumps({"source": source, "train": len(train), "test": len(test), "base": base,
                  "fixed_accuracy": fixed, "quota": quota}), flush=True)
for name in alternatives:
    gain = [signed(row, name) for row in test]
    print(json.dumps({"alternative": name, "rescues": gain.count(1), "regressions": gain.count(-1),
                      "oracle_gain": min(gain.count(1), quota) / len(test)}), flush=True)

choices = [max(alternatives, key=lambda name: rank(row, name)) for row in test]
ranked = sorted(range(len(test)), key=lambda i: -rank(test[i], choices[i]))[:quota]
oracle_choices = [max(alternatives, key=lambda name: signed(row, name)) for row in test]
oracle = sorted(range(len(test)), key=lambda i: -signed(test[i], oracle_choices[i]))[:quota]
train_margins = sorted(row["margin"][base] for row in train)
cuts = [train_margins[len(train) * fraction // 4] for fraction in (1, 2, 3)]

def margin_bin(row):
    return sum(row["margin"][base] > cut for cut in cuts)

def local_scores(row, use_text):
    query = terms[row["id"]]
    neighbors = [sample for sample in train if margin_bin(sample) == margin_bin(row)]
    if use_text:
        neighbors.sort(key=lambda sample: len(query & terms[sample["id"]]) /
                       max(1, len(query | terms[sample["id"]])), reverse=True)
        neighbors = neighbors[:12]
    return {name: (sum(signed(sample, name) for sample in neighbors) + 8 * average[name]) /
            (len(neighbors) + 8) for name in alternatives}

policies = []
for policy, use_text in (("confidence_bin", False), ("local_text_and_confidence", True)):
    estimates = [local_scores(row, use_text) for row in test]
    selected_models = [max(scores, key=scores.get) for scores in estimates]
    selected_cases = sorted(range(len(test)), key=lambda i: -estimates[i][selected_models[i]])[:quota]
    policies.append((policy, selected_models, selected_cases))

for name, chosen, selected in (
    ("subject_required", choices, ranked),
    ("subject_optional", choices, [i for i in ranked if rank(test[i], choices[i]) > 0]),
    *policies,
    ("oracle", oracle_choices, oracle),
):
    active = set(selected)
    effects = [signed(row, chosen[i]) if i in active else 0 for i, row in enumerate(test)]
    rng = random.Random(762)
    draws = sorted(statistics.mean(rng.choices(effects, k=len(effects))) for _ in range(4000))
    print(json.dumps({"policy": name, "switches": len(active), "accuracy": fixed + statistics.mean(effects),
                      "gain": statistics.mean(effects), "paired_95ci": [draws[100], draws[3899]],
                      "selection": Counter(chosen[i] for i in active)}), flush=True)

rng = random.Random(318)
draws = sorted(sum(signed(test[i], rng.choice(alternatives))
                   for i in rng.sample(range(len(test)), quota)) / len(test) for _ in range(4000))
print(json.dumps({"policy": "random", "switches": quota, "expected_accuracy": fixed + statistics.mean(draws),
                  "random_gain_95pct_range": [draws[100], draws[3899]]}), flush=True)

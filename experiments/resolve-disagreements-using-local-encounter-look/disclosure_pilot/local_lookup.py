"""Replay disagreement policies with deterministic, local encounter lookup."""
import json
import random
import re
from collections import Counter

from audit_consult import cases, fields, normalize, rows
from date_replay import DATE, HEADER, SEPARATOR

DIAGNOSIS = re.compile(r"encounter where (.+?) was first documented", re.I)


def lookup(case, strategy):
    notes = [(match[1], note) for note in case["documents"].split(SEPARATOR)
             if (match := HEADER.match(note))]
    if case["kind"] == "cc-date":
        dates = DATE.findall(case["question"])
        matched = [note for day, note in notes if dates == [day]]
    elif strategy == "date_and_diagnosis" and (name := DIAGNOSIS.search(case["question"])):
        term = re.compile(r"(?<!\w)" + re.escape(normalize(name[1])) + r"(?!\w)")
        hits = [(day, note) for day, note in notes if term.search(normalize(note))]
        first = min((day for day, _ in hits), default=None)
        matched = [note for day, note in hits if day == first]
    else:
        return None
    if len(matched) != 1:
        return None
    complaints = fields(matched[0])
    options = [option[0] for option in case["options"].splitlines()
               if normalize(option[3:]) in complaints]
    return options[0] if len(options) == 1 else None


paired = {label: [] for label in ("cloud_initial", "longer_context_fallback",
                                  "date_only", "date_and_diagnosis")}
counts = Counter()
for case, row in zip(cases, rows):
    for strategy in ("date_only", "date_and_diagnosis"):
        retrieved = lookup(case, strategy) if row["disagreement"] else None
        if retrieved:
            counts[strategy, case["kind"], "answered"] += 1
            counts[strategy, case["kind"], "correct"] += retrieved == row["gold"]
        paired[strategy].append(int((retrieved or row["cloud_initial"]) == row["gold"]))
    for arm in ("cloud_initial", "longer_context_fallback"):
        paired[arm].append(int(row[arm] == row["gold"]))

for arm, correct in paired.items():
    result = {"policy": arm, "n": len(correct), "accuracy": sum(correct) / len(correct)}
    for baseline in ("cloud_initial", "longer_context_fallback"):
        diffs = [a - b for a, b in zip(correct, paired[baseline])]
        rng = random.Random(62011)
        draws = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(5000))
        result[f"vs_{baseline}"] = {"gain": sum(diffs) / len(diffs),
                                  "paired_95ci": [draws[125], draws[4874]]}
    print(json.dumps(result))
for strategy in ("date_only", "date_and_diagnosis"):
    for kind in ("cc-date", "cc-dx"):
        print(json.dumps({"strategy": strategy, "kind": kind,
                          "lookup_answers": counts[strategy, kind, "answered"],
                          "lookup_correct": counts[strategy, kind, "correct"]}))

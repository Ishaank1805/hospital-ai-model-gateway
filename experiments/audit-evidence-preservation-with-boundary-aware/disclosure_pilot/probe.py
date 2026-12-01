import random
import hashlib
import math
import json
import re
from pathlib import Path

import numpy as np

COHORT = Path.home() / "tah/datasets/longhealth/benchmark_v5.json"
LABELS = "ABCDE"
MAX_INPUT_TOKENS = 2500
MODELS = {
    "edge": ("2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "cloud": ("9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}
raw = COHORT.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45"
benchmark = json.loads(raw)
cases = []
excluded = []
for patient_id, patient in sorted(benchmark.items()):
    original = {q["No"] for q in random.Random(f"403:{patient_id}").sample(patient["questions"], 8)}
    for question in patient["questions"]:
        if question["No"] in original:
            continue
        options = [question[f"answer_{label.lower()}"] for label in LABELS]
        if options.count(question["correct"]) != 1 or any("\n" in option for option in options):
            excluded.append(f"{patient_id}:{question['No']}")
            continue
        notes = list(patient["texts"].values())
        random.Random(f"403:{patient_id}:{question['No']}").shuffle(notes)
        cases.append({
            "id": f"{patient_id}:{question['No']}", "patient_id": patient_id,
            "documents": "\n\n-------------- NEW DOCUMENT --------------\n\n".join(notes),
            "question": question["question"], "correct": question["correct"],
            "options": "\n".join(f"{label}: {question[f'answer_{label.lower()}']}" for label in LABELS),
        })
assert len(cases) == len({case["id"] for case in cases})
assert len(cases) + len(excluded) == sum(len(p["questions"])-8 for p in benchmark.values())
print(json.dumps({"items":len(cases),"excluded_ambiguous_or_multiline":excluded}),flush=True)
assert len(benchmark) == 20

source="56e5955a-22b1-4f56-a338-f3fc61da8410"
path=Path.home()/"tah/engine/runs"/source/"repo/disclosure_pilot/cloud.jsonl"
raw=path.read_bytes()
rows=[json.loads(line) for line in raw.splitlines()]
indexed={(r["id"],r["arm"]):r for r in rows}
assert len(rows)==len(indexed)==len(cases)*2
print(json.dumps({"run":source,"sha256":hashlib.sha256(raw).hexdigest()}))

def normal(text):
    return " ".join(text.casefold().split())

def evidence(case):
    patient=benchmark[case["patient_id"]]
    question=next(q for q in patient["questions"] if f"{case['patient_id']}:{q['No']}"==case["id"])
    result=[]
    for note_id,locations in question.get("answer_location",{}).items():
        note=patient["texts"].get(note_id,"")
        for start,end in zip(locations.get("start",[]),locations.get("end",[])):
            lo,hi=int(start*len(note)),math.ceil(end*len(note))
            if not 0<=lo<hi<=len(note):
                continue
            while lo>0 and not note[lo-1].isspace():
                lo-=1
            while hi<len(note) and not note[hi].isspace():
                hi+=1
            span=normal(note[lo:hi])
            if span:
                result.append(span)
    return result

spans=[evidence(case) for case in cases]
valid=np.asarray([bool(values) for values in spans])
gold=np.asarray([next(LABELS.index(line[0]) for line in case["options"].splitlines()
                      if line[3:]==case["correct"]) for case in cases])
groups=[np.flatnonzero([c["patient_id"]==patient for c in cases]) for patient in sorted(benchmark)]
draws=np.random.default_rng(403).integers(0,len(groups),size=(5000,len(groups)))
denominator=np.asarray([valid[g].sum() for g in groups])[draws].sum(axis=1)
for arm in ("passages","bounded"):
    selected=[indexed[c["id"],arm] for c in cases]
    payloads=[" "+normal(r["payload"])+" " for r in selected]
    assert all(len(r["payload"].encode())==r["chart_bytes"] for r in selected)
    matches=[[f" {span} " in payload for span in values] for values,payload in zip(spans,payloads)]
    any_span=np.asarray([any(row) for row in matches])
    full=np.asarray([bool(row) and all(row) for row in matches])
    correct=np.asarray([np.argmax(r["logits"]) for r in selected])==gold
    if arm=="passages":
        reference=any_span
    delta=(any_span.astype(float)-reference)*valid
    cluster=np.array([delta[g].sum() for g in groups])
    print(json.dumps({"arm":arm,"annotated_items":int(valid.sum()),
                      "any_complete_span":float(any_span[valid].mean()),
                      "all_complete_spans":float(full[valid].mean()),
                      "correct_with_complete_span":int((correct&any_span).sum()),
                      "gain_any_span_vs_passages":delta.sum()/valid.sum(),
                      "paired_95ci":np.quantile(cluster[draws].sum(axis=1)/denominator,[.025,.975]).tolist()}))

import random
import hashlib
import json
import re
import sys
import time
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

def evaluate():
    root=Path.home()/"tah/engine/runs"
    calibration=root/"ca548f7a-d4ac-44a5-bdfd-f214c0f49bf8"/"repo/disclosure_pilot/edge.jsonl"
    cached=root/"7ef015d2-a8e6-4b1d-a760-4f1b7293c7a4"/"repo/disclosure_pilot/cloud.jsonl"
    def read(path,arms,ids):
        raw=path.read_bytes()
        rows=[json.loads(line) for line in raw.splitlines() if line]
        indexed={(r["id"],r["arm"]):r for r in rows if r["arm"] in arms}
        assert set(indexed)=={(i,arm) for i in ids for arm in arms}
        assert sum(r["arm"] in arms for r in rows)==len(indexed)
        print(json.dumps({"source":str(path.parent.parent.parent.name),"sha256":hashlib.sha256(raw).hexdigest()}))
        return [[indexed[i,arm] for i in ids] for arm in arms]

    ids=[c["id"] for c in cases]
    calibration_ids=[f"{pid}:{q['No']}" for pid,patient in sorted(benchmark.items())
                     for q in random.Random(f"403:{pid}").sample(patient["questions"],8)]
    assert len(set(calibration_ids))==160 and not set(ids)&set(calibration_ids)
    training,=read(calibration,["ranked"],calibration_ids)
    verified=root/"9f1e809c-e6c1-4b89-9450-a36e62abaada"/"repo/disclosure_pilot/edge.jsonl"
    edge,=read(verified,["ranked"],ids)
    single,passages=read(cached,["matched_question","all_options"],ids)
    def margin(rows):
        values=np.sort(np.asarray([r["logits"] for r in rows]),axis=1)
        return values[:,-1]-values[:,-2]

    calibration_margins=margin(training)
    edge_margins=margin(edge)
    gate=np.zeros(len(cases),dtype=bool)
    groups=[np.flatnonzero([c["patient_id"]==pid for c in cases]) for pid in sorted(benchmark)]
    for index,group in enumerate(groups):
        threshold=np.quantile(np.delete(calibration_margins,np.arange(index*8,index*8+8)),.25)
        gate[group]=edge_margins[group]<threshold
    gold=np.array([next(LABELS.index(o[0]) for o in c["options"].splitlines() if o[3:]==c["correct"]) for c in cases])
    local=np.array([np.argmax(r["logits"]) for r in edge])
    draws=np.random.default_rng(403).integers(0,len(groups),size=(5000,len(groups)))
    counts=np.array([len(g) for g in groups])[draws].sum(axis=1)
    reference=local==gold
    for arm,rows in (("local",edge),("question_only",single),("all_options",passages)):
        used=gate if arm!="local" else np.zeros_like(gate)
        output=np.where(used,[np.argmax(r["logits"]) for r in rows],local)
        correct=output==gold
        if arm=="question_only":
            single_correct=correct
        base=single_correct if arm=="all_options" else reference
        delta=correct.astype(float)-base
        cluster=np.array([delta[g].sum() for g in groups])
        print(json.dumps({"arm":arm,"items":len(cases),"patients":len(groups),"accuracy":correct.mean(),
                          "cloud_calls":int(used.sum()),"chart_bytes":sum(r["chart_bytes"] for r,u in zip(rows,used) if u),
                          "reference":"question_only" if arm=="all_options" else "local",
                          "gain":delta.mean(),
                          "paired_95ci":np.quantile(cluster[draws].sum(axis=1)/counts,[.025,.975]).tolist()}),flush=True)

evaluate()

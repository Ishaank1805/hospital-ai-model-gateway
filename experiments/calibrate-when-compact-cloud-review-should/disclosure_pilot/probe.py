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
    cached=root/"c657e945-0a79-4bd4-adc0-186fbf36b2de"/"repo/disclosure_pilot/cloud.jsonl"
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
    pilot_cloud=root/"31b50e01-e62e-4d74-a35e-4784a80efcb0"/"repo/disclosure_pilot/cloud.jsonl"
    training_cloud,=read(pilot_cloud,["passages"],calibration_ids)
    single,passages=read(cached,["single_note","passages"],ids)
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
    calibration_gold=np.array([
        LABELS.index(next(label for label in LABELS if q[f"answer_{label.lower()}"]==q["correct"]))
        for pid,patient in sorted(benchmark.items())
        for q in random.Random(f"403:{pid}").sample(patient["questions"],8)
    ])
    def logits(rows):
        return np.array([r["logits"] for r in rows])
    def features(e,c):
        a,b=e.argmax(axis=1),c.argmax(axis=1)
        idx=np.arange(len(e))
        return np.column_stack([e[idx,a]-e[idx,b], c[idx,b]-c[idx,a]])
    e,c=logits(edge),logits(passages)
    et,ct=logits(training),logits(training_cloud)
    cloud=c.argmax(axis=1)
    disagreements=local!=cloud
    xt,x=features(et,ct),features(e,c)
    yt=(ct.argmax(axis=1)==calibration_gold).astype(float)-(et.argmax(axis=1)==calibration_gold)
    scores=np.zeros(len(cases))
    for index,group in enumerate(groups):
        train=np.delete(np.arange(160),np.arange(index*8,index*8+8))
        threshold=np.quantile(calibration_margins[train],.25)
        train=train[(calibration_margins[train]<threshold)&(et[train].argmax(axis=1)!=ct[train].argmax(axis=1))]
        assert len(train)>0
        mean=xt[train].mean(axis=0)
        std=np.maximum(xt[train].std(axis=0),1e-6)
        z=(xt[train]-mean)/std
        offset=yt[train].mean()
        beta=np.linalg.solve(z.T@z+10*np.eye(2),z.T@(yt[train]-offset))
        scores[group]=(x[group]-mean)/std@beta+offset
    reference=np.where(gate,cloud,local)==gold
    for arm,override in (
        ("retain_edge",np.zeros_like(gate)),
        ("always_override",gate),
        ("sum_logits",gate&(x[:,1]>x[:,0])),
        ("signed_override",gate&(scores>0)),
    ):
        override=override&disagreements
        correct=np.where(override,cloud,local)==gold
        delta=correct.astype(float)-reference
        cluster=np.array([delta[g].sum() for g in groups])
        print(json.dumps({"arm":arm,"accuracy":correct.mean(),"items":len(cases),
                          "cloud_calls":0 if arm=="retain_edge" else int(gate.sum()),
                          "overrides":int(override.sum()),
                          "rescues":int((correct&(local!=gold)).sum()),
                          "regressions":int((~correct&(local==gold)).sum()),
                          "gain_vs_always_override":delta.mean(),
                          "paired_95ci":np.quantile(cluster[draws].sum(axis=1)/counts,[.025,.975]).tolist()}),flush=True)

evaluate()

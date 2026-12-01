import random
import hashlib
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
for patient_id, patient in sorted(benchmark.items()):
    questions = random.Random(f"403:{patient_id}").sample(patient["questions"], 8)
    for question in questions:
        notes = list(patient["texts"].values())
        random.Random(f"403:{patient_id}:{question['No']}").shuffle(notes)
        cases.append({
            "id": f"{patient_id}:{question['No']}", "patient_id": patient_id,
            "documents": "\n\n-------------- NEW DOCUMENT --------------\n\n".join(notes),
            "question": question["question"], "correct": question["correct"],
            "options": "\n".join(f"{label}: {question[f'answer_{label.lower()}']}" for label in LABELS),
        })
assert len(cases) == len({case["id"] for case in cases}) == 160
assert len(benchmark) == 20

RUN = "ca548f7a-d4ac-44a5-bdfd-f214c0f49bf8"
root = Path.home() / "tah/engine/runs" / RUN / "repo/disclosure_pilot"

def load_rows(role, arm, source=RUN):
    raw = (root.parents[2]/source/"repo/disclosure_pilot"/f"{role}.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    subset = {r["id"]:r for r in rows if r["arm"]==arm}
    assert len(rows)==(480 if source==RUN else 320) and set(subset)=={c["id"] for c in cases}
    print(json.dumps({"role":role,"source":source,"sha256":hashlib.sha256(raw).hexdigest()}))
    return [subset[c["id"]] for c in cases]

edge,cloud = load_rows("edge", "ranked"),load_rows("cloud", "ranked")
PACK = "31b50e01-e62e-4d74-a35e-4784a80efcb0"
single = load_rows("cloud", "single_note", PACK)
passages = load_rows("cloud", "passages", PACK)
logits = np.sort(np.asarray([r["logits"] for r in edge]),axis=1)
margin = logits[:,-1]-logits[:,-2]
gold = np.array([next(LABELS.index(line[0]) for line in c["options"].splitlines()
                      if line[3:]==c["correct"]) for c in cases])
ec,cc,sc,pc = [np.asarray([np.argmax(r["logits"]) for r in rows])==gold for rows in (edge,cloud,single,passages)]
edge_logits = np.array([row["logits"] for row in edge])
edge_logits -= edge_logits.mean(axis=1, keepdims=True)
cloud_logits = np.array([row["logits"] for row in passages])
cloud_logits -= cloud_logits.mean(axis=1, keepdims=True)
draft = edge_logits.argmax(axis=1)
groups = np.array([np.flatnonzero([case["patient_id"]==patient for case in cases])
                   for patient in sorted(benchmark)])
assert groups.shape==(20,8)
gain = pc.astype(float)-ec
disagreement = (draft!=cloud_logits.argmax(axis=1)).astype(float)
metadata = np.array([[np.log1p(len(case["question"].split())),
                      np.log1p(len(case["documents"].encode())),
                      row["chart_bytes"]/2400] for case,row in zip(cases,passages)])
features = {
    "margin": margin[:,None],
    "logits": edge_logits,
    "logits_metadata": np.column_stack([edge_logits,margin,metadata]),
}
def crossfit(x,y):
    predictions = np.empty_like(y,dtype=float)
    for test in groups:
        train = np.setdiff1d(np.arange(len(cases)),test)
        mean = x[train].mean(axis=0)
        scale = np.maximum(x[train].std(axis=0),1e-6)
        z = (x-mean)/scale
        offset = y[train].mean(axis=0)
        design = z[train]
        beta = np.linalg.solve(design.T@design + 10*np.eye(z.shape[1]),design.T@(y[train]-offset))
        predictions[test] = z[test]@beta + offset
    return predictions

scores={"confidence_margin":-margin,"oracle_gain":gain}
for name,x in features.items():
    scores[f"{name}_gain"]=crossfit(x,gain)
    scores[f"{name}_disagreement"]=crossfit(x,disagreement)
    scores[f"{name}_teacher_logits"]=-crossfit(x,cloud_logits)[np.arange(len(cases)),draft]
for seed in range(5):
    scores[f"random_{seed}"]=np.random.default_rng(seed).random(len(cases))
draws=np.random.default_rng(403).integers(0,len(groups),size=(5000,len(groups)))
for quota in (1,2,3):
    for policy,score in scores.items():
        selected=groups[np.arange(len(groups))[:,None],np.argsort(-score[groups],axis=1,kind="stable")[:,:quota]].ravel()
        use=np.isin(np.arange(len(cases)),selected)
        correct=np.where(use,pc,ec)
        if policy=="confidence_margin":
            baseline=correct
        delta=(correct.astype(float)-baseline)[groups].mean(axis=1)
        print(json.dumps({"policy":policy,"calls_per_patient":quota,"accuracy":correct.mean(),
                          "gain_vs_margin":delta.mean(),
                          "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                          "chart_bytes":sum(passages[i]["chart_bytes"] for i in selected)}))

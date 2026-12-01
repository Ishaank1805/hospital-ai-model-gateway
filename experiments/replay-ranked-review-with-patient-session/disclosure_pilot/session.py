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

def ranked_rows(role):
    raw = (root/f"{role}.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    subset = {r["id"]:r for r in rows if r["arm"]=="ranked"}
    assert len(rows)==480 and set(subset)=={c["id"] for c in cases}
    print(json.dumps({"role":role,"source":RUN,"sha256":hashlib.sha256(raw).hexdigest()}))
    return [subset[c["id"]] for c in cases]

edge,cloud = ranked_rows("edge"),ranked_rows("cloud")
logits = np.sort(np.asarray([r["logits"] for r in edge]),axis=1)
margin = logits[:,-1]-logits[:,-2]
gold = np.array([next(LABELS.index(line[0]) for line in c["options"].splitlines()
                      if line[3:]==c["correct"]) for c in cases])
ec,cc = [np.asarray([np.argmax(r["logits"]) for r in rows])==gold for rows in (edge,cloud)]
separator = "\n\n-------------- NEW DOCUMENT --------------\n\n"
tokens = re.compile(r"\w+")

def coverage(case, byte_count):
    notes=case["documents"].split(separator)
    terms=set(tokens.findall(case["question"].lower()))
    sets=[set(tokens.findall(note.lower())) for note in notes]
    weights={term:np.log((len(notes)+1)/(1+sum(term in part for part in sets))) for term in sorted(terms)}
    date=re.search(r"\b\d{4}-\d{2}-\d{2}\b",case["question"])
    def rank(i):
        return (date is not None and notes[i].startswith(f"Encounter date: {date[0]}"),
                sum(weight for term,weight in weights.items() if term in sets[i]))
    offsets={}
    for i in sorted(range(len(notes)),key=rank,reverse=True):
        if byte_count <= 0:
            break
        raw=notes[i].encode()
        key=hashlib.sha256(raw).hexdigest()
        offsets[key]=max(offsets.get(key,0),min(len(raw),byte_count))
        byte_count-=len(raw)+len(separator.encode())
    assert byte_count<=0
    total=sum(len(value.encode()) for value in set(notes))
    return total,offsets

groups=[np.array([i for i,c in enumerate(cases) if c["patient_id"]==pid]) for pid in sorted(benchmark)]
draws=np.random.default_rng(403).integers(0,len(groups),size=(5000,len(groups)))
spans=[coverage(c,r["chart_bytes"]) for c,r in zip(cases,cloud)]
baseline=None
for cap in (1.0,.5,.3,.15):
    accuracies=[]
    unique_shares=[]
    calls=0
    chart_bytes=0
    blocked=0
    for group in groups:
        threshold=np.quantile(np.delete(margin,group),.25)
        seen={}
        correct=[]
        for i in group:
            chart_total,payload=spans[i]
            updated=seen.copy()
            for key,size in payload.items():
                updated[key]=max(updated.get(key,0),size)
            send=margin[i]<threshold and sum(updated.values())<=cap*chart_total
            blocked+=int(margin[i]<threshold and not send)
            if send:
                seen=updated
                calls+=1
                chart_bytes+=cloud[i]["chart_bytes"]
            correct.append(cc[i] if send else ec[i])
        accuracies.append(np.mean(correct))
        unique_shares.append(sum(seen.values())/chart_total)
    accuracies=np.asarray(accuracies)
    if baseline is None:
        baseline=accuracies
    delta=accuracies-baseline
    print(json.dumps({"cap":cap,"items":len(cases),"patients":len(groups),"accuracy":accuracies.mean(),
                      "gain_vs_uncapped":delta.mean(),
                      "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                      "calls":calls,"chart_bytes":chart_bytes,"blocked":blocked,
                      "mean_unique_chart_share":np.mean(unique_shares),
                      "max_unique_chart_share":max(unique_shares)}))

import random
import hashlib
import math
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

separator = "\n\n-------------- NEW DOCUMENT --------------\n\n"
tokens = re.compile(r"\w+")

def compact_coverage(case, byte_count):
    notes = case["documents"].split(separator)
    terms = set(tokens.findall(case["question"].lower()))
    chunks = []
    for note in notes:
        key = hashlib.sha256(note.encode()).hexdigest()
        words = list(re.finditer(r"\S+",note))
        for start in range(0,len(words),90):
            matches = words[start:start+90]
            text = " ".join(match[0] for match in matches)
            chunks.append((key,note,matches,set(tokens.findall(text.lower()))))
    weights = {term:np.log((len(chunks)+1)/(1+sum(term in part for *_,part in chunks)))
               for term in sorted(terms)}
    chunks.sort(key=lambda row:sum(w for t,w in weights.items() if t in row[3]),reverse=True)
    masks={}
    for key,note,matches,_ in chunks:
        for match in matches:
            if byte_count<=0:
                break
            raw=match[0].encode()
            retained=raw[:byte_count].decode(errors="ignore").encode()
            start=len(note[:match.start()].encode())
            masks[key]=masks.get(key,0) | (((1<<len(retained))-1)<<start)
            byte_count-=len(raw)+1
        byte_count-=1
        if byte_count<=0:
            break
    assert byte_count<=0
    return sum(len(note.encode()) for note in set(notes)),masks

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
    def evidence_coverage(case, row):
        patient=benchmark[case["patient_id"]]
        question=next(q for q in patient["questions"] if
                      f"{case['patient_id']}:{q['No']}"==case["id"])
        _, masks=compact_coverage(case,row["chart_bytes"])
        retrieved=0
        annotated=0
        for tid, location in question.get("answer_location",{}).items():
            note=patient["texts"].get(tid,"")
            key=hashlib.sha256(note.encode()).hexdigest()
            for start,end in zip(location.get("start",[]),location.get("end",[])):
                lo,hi=int(start*len(note)),math.ceil(end*len(note))
                if not 0<=lo<hi<=len(note):
                    continue
                for word in re.finditer(r"\S+",note):
                    if word.end()<=lo or word.start()>=hi:
                        continue
                    offset=len(note[:word.start()].encode())
                    size=len(word[0].encode())
                    word_bits=((1<<size)-1)<<offset
                    annotated+=size
                    retrieved+=(masks.get(key,0)&word_bits).bit_count()
        return retrieved/annotated if annotated else np.nan

    coverage=np.array([evidence_coverage(case,row) for case,row in zip(cases,passages)])
    cloud=np.array([np.argmax(r["logits"]) for r in passages])
    ec,cc=local==gold,cloud==gold
    for label,subset in (
        ("all_annotated",np.isfinite(coverage)),
        ("reviewed_unannotated",gate&~np.isfinite(coverage)),
        ("reviewed_zero_overlap",gate&(coverage==0)),
        ("reviewed_partial_overlap",gate&(coverage>0)&(coverage<.5)),
        ("reviewed_half_or_more",gate&(coverage>=.5)),
    ):
        if not subset.any():
            print(json.dumps({"stratum":label,"items":0}))
            continue
        print(json.dumps({"stratum":label,"items":int(subset.sum()),
                          "mean_annotated_word_byte_coverage":float(coverage[subset].mean()) if np.isfinite(coverage[subset]).all() else None,
                          "edge_correct":int((subset&ec).sum()),"cloud_correct":int((subset&cc).sum()),
                          "rescues":int((subset&~ec&cc).sum()),"regressions":int((subset&ec&~cc).sum())}),flush=True)
    for minimum in (0.01,.5,1.):
        keep=gate&(coverage>=minimum)
        correct=np.where(keep,cc,ec)
        baseline=np.where(gate,cc,ec)
        delta=correct.astype(float)-baseline
        cluster=np.array([delta[group].sum() for group in groups])
        print(json.dumps({"annotation_oracle_minimum":minimum,"accuracy":correct.mean(),
                          "accepted_reviews":int(keep.sum()),"gain_vs_unconditional":delta.mean(),
                          "paired_95ci":np.quantile(cluster[draws].sum(axis=1)/counts,[.025,.975]).tolist()}),flush=True)

evaluate()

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
separator = "\n\n-------------- NEW DOCUMENT --------------\n\n"
tokens = re.compile(r"\w+")

def coverage(case, byte_count, single=False):
    notes=case["documents"].split(separator)
    terms=set(tokens.findall(case["question"].lower()))
    sets=[set(tokens.findall(note.lower())) for note in notes]
    weights={term:np.log((len(notes)+1)/(1+sum(term in part for part in sets))) for term in sorted(terms)}
    date=re.search(r"\b\d{4}-\d{2}-\d{2}\b",case["question"])
    def rank(i):
        return (date is not None and notes[i].startswith(f"Encounter date: {date[0]}"),
                sum(weight for term,weight in weights.items() if term in sets[i]))
    offsets={}
    if single:
        order = [max(range(len(notes)), key=lambda i: len(terms & sets[i]))]
    else:
        order = sorted(range(len(notes)),key=rank,reverse=True)
    for i in order:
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

def prefix_masks(item):
    total,lengths=item
    return total,{key:(1<<length)-1 for key,length in lengths.items()}

ranked_masks=[prefix_masks(item) for item in spans]
single_masks=[prefix_masks(coverage(c,r["chart_bytes"],single=True)) for c,r in zip(cases,single)]
passage_masks=[compact_coverage(c,r["chart_bytes"]) for c,r in zip(cases,passages)]
actions={
    "ranked":(cloud,cc,ranked_masks),
    "single":(single,sc,single_masks),
    "passages":(passages,pc,passage_masks),
}
rng=np.random.default_rng(401)
orders=[[rng.permutation(group) for group in groups] for _ in range(100)]
thresholds=[np.quantile(np.delete(margin,group),.25) for group in groups]

def replay(group, threshold, cap, action):
    rows,results,masks=actions[action]
    seen={}
    correct=[]
    calls=0
    sent=0
    for i in group:
        answer=ec[i]
        if margin[i]<threshold:
            total,payload=masks[i]
            candidate=seen.copy()
            for key,bits in payload.items():
                candidate[key]=candidate.get(key,0)|bits
            if sum(bits.bit_count() for bits in candidate.values())<=cap*total:
                seen=candidate
                answer=results[i]
                calls+=1
                sent+=rows[i]["chart_bytes"]
        correct.append(answer)
    return float(np.mean(correct)),calls,sent

for cap in (.15,.30):
    baseline=None
    for action in ("ranked","single","passages"):
        results=np.asarray([[replay(group,threshold,cap,action)
                             for group,threshold in zip(order,thresholds)] for order in orders])
        accuracy=results[:,:,0]
        if action=="ranked":
            baseline=accuracy
        delta=accuracy-baseline
        patient_delta=delta.mean(axis=0)
        print(json.dumps({"cap":cap,"action":action,"order_repeats":len(orders),
                          "accuracy":accuracy.mean(),"mean_calls":results[:,:,1].sum(axis=1).mean(),
                          "mean_chart_bytes":results[:,:,2].sum(axis=1).mean(),
                          "gain_vs_ranked":delta.mean(),
                          "order_gain_min_max":[delta.mean(axis=1).min(),delta.mean(axis=1).max()],
                          "paired_95ci":np.quantile(patient_delta[draws].mean(axis=1),[.025,.975]).tolist()}))
        if action=="single":
            single_accuracy=accuracy
        if action=="passages":
            delta=accuracy-single_accuracy
            print(json.dumps({"cap":cap,"contrast":"passages_vs_single","gain":delta.mean(),
                              "paired_95ci":np.quantile(delta.mean(axis=0)[draws].mean(axis=1),[.025,.975]).tolist()}))

import gzip
import json
import re
from pathlib import Path

import numpy as np

RUN = "14989c93-0ea6-4f9e-857e-c02cb6c54858"
with gzip.open("cohort.jsonl.gz", "rt") as stream:
    cases = [json.loads(line) for line in stream]
root = Path.home() / "tah/engine/runs" / RUN / "repo/disclosure_pilot"
def read(role):
    rows = [json.loads(line) for line in (root/f"{role}.jsonl").read_text().splitlines()]
    result = {r["id"]:r for r in rows if r["arm"]=="ranked"}
    assert len(rows)==480 and set(result)=={c["id"] for c in cases}
    return [result[c["id"]] for c in cases]
edge_rows, cloud_rows = read("edge"), read("cloud")
assert len(cases) == len({c["patient_id"] for c in cases}) == 160

def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))

def lookup(case):
    options = {normalize(line[3:]):line[0] for line in case["options"].splitlines()}
    notes = []
    for section in case["documents"].split("\n\n-------------- NEW DOCUMENT --------------\n\n"):
        date = re.match(r"Encounter date: (\d{4}-\d\d-\d\d)",section)
        complaint = re.search(r"(?im)^CHIEF COMPLAINT:\s*([^\n]+)",section)
        if date and complaint:
            notes.append((date[1],options.get(normalize(complaint[1])),section[complaint.end():]))
    question = case["question"]
    date = re.fullmatch(r"What was the chief complaint at this patient's encounter on (\d{4}-\d\d-\d\d)\?",question)
    if date:
        matched = [answer for when,answer,_ in notes if when==date[1]]
        return matched[0] if len(matched)==1 else None
    diagnosis = re.fullmatch(r"What was the chief complaint at the encounter where (.+) was first documented for this patient\?",question)
    if diagnosis:
        term = " "+normalize(diagnosis[1])+" "
        matched = sorted(((when,answer) for when,answer,body in notes
                         if term in " "+normalize(body)+" "), key=lambda row: row[0])
        if matched and (len(matched)==1 or matched[0][0]!=matched[1][0]):
            return matched[0][1]
    return None

def predict(rows):
    return np.array(["ABCDE"[np.argmax(r["logits"])] for r in rows])
edge,cloud = predict(edge_rows),predict(cloud_rows)
gold=np.array([next(o[0] for o in c["options"].splitlines() if o[3:]==c["correct"]) for c in cases])
lookup_answers=np.array([lookup(c) or "" for c in cases])
date=np.array([c["kind"]=="cc-date" for c in cases])
for mask,name in ((date,"date"),(~date,"diagnosis")):
    covered=mask & (lookup_answers!="")
    print(json.dumps({"kind":name,"items":int(mask.sum()),"lookup_answered":int(covered.sum()),
                      "lookup_correct":int((covered & (lookup_answers==gold)).sum()),
                      "ranked_edge_correct":int((mask & (edge==gold)).sum())}))
logits=np.sort([r["logits"] for r in edge_rows],axis=1)
order=np.argsort(logits[:,-1]-logits[:,-2],kind="stable")
rng=np.random.default_rng(403)
draws=np.column_stack([rng.choice(np.flatnonzero(mask),size=(5000,80)) for mask in (date,~date)])
baseline_gate=np.isin(np.arange(160),order[:40])
baseline=np.where(baseline_gate,cloud,edge)
for policy,accept,quota in (("ranked_edge",False & date,0),
                            ("direct_ranked_40",False & date,40),
                            ("date_lookup_then_edge",date & (lookup_answers!=""),0),
                            ("date_lookup_then_route",date & (lookup_answers!=""),40),
                            ("all_lookup_then_route",lookup_answers!="",40)):
    gate=np.isin(np.arange(160),order[~accept[order]][:quota])
    pred=np.where(accept,lookup_answers,np.where(gate,cloud,edge))
    good=pred==gold
    delta=good.astype(float)-(baseline==gold)
    print(json.dumps({"policy":policy,"accuracy":good.mean(),"lookup_answers":int(accept.sum()),
                      "calls":int(gate.sum()),"chart_bytes":sum(r["chart_bytes"] for r,use in zip(cloud_rows,gate) if use),
                      "gain_vs_direct_ranked_40":delta.mean(),
                      "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}))

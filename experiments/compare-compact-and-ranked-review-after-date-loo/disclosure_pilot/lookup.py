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
compact_path = root.parents[2]/"afb89e66-5737-4a70-b9d8-989f5392f497"/"repo/disclosure_pilot/cloud.jsonl"
compact_rows = [json.loads(line) for line in compact_path.read_text().splitlines()]
compact = {r["id"]:r for r in compact_rows if r["arm"]=="passages"}
assert len(compact_rows)==320 and set(compact)=={c["id"] for c in cases}
compact_rows = [compact[c["id"]] for c in cases]
compact_choice = predict(compact_rows)
scores = np.sort([r["logits"] for r in edge_rows], axis=1)
order = np.argsort(scores[:,-1]-scores[:,-2],kind="stable")
order = order[~date[order]]
local = np.where(date & (lookup_answers!=""),lookup_answers,edge)
draws = np.random.default_rng(403).choice(order,size=(5000,len(order)))
ranked_selected = order[:20]
budget = sum(cloud_rows[i]["chart_bytes"] for i in ranked_selected)
remaining = budget
compact_selected = []
for index in order:
    cost = compact_rows[index]["chart_bytes"]
    if cost<=remaining:
        remaining -= cost
        compact_selected.append(index)
reference=local.copy()
reference[ranked_selected]=cloud[ranked_selected]
for name,selected,choices,rows in (
    ("local", np.array([],dtype=int), edge, edge_rows),
    ("ranked_20", ranked_selected, cloud, cloud_rows),
    ("compact_20", ranked_selected, compact_choice, compact_rows),
    ("compact_at_ranked_budget", np.array(compact_selected,dtype=int), compact_choice, compact_rows),
):
    output=local.copy()
    output[selected]=choices[selected]
    correct=output==gold
    delta=correct.astype(float)-(reference==gold)
    print(json.dumps({"policy":name,"diagnosis_accuracy":correct[~date].mean(),
                      "overall_accuracy":correct.mean(),"cloud_calls":len(selected),
                      "chart_bytes":sum(rows[i]["chart_bytes"] for i in selected),
                      "diagnosis_gain_vs_ranked_20":delta[~date].mean(),
                      "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}))

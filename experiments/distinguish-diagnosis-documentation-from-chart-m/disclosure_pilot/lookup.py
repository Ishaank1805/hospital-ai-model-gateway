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

def section_text(body, allowed):
    if allowed is None:
        return body
    headers = list(re.finditer(r"(?m)^([A-Z][A-Z /&_-]+):", body))
    return " ".join(body[header.end():headers[i+1].start() if i+1 < len(headers) else len(body)]
                    for i, header in enumerate(headers) if header[1] in allowed)

def lookup(case, allowed=None, unique=False):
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
                         if term in " "+normalize(section_text(body, allowed))+" "), key=lambda row: row[0])
        if unique and len(matched) != 1:
            return None
        if matched and (len(matched)==1 or matched[0][0]!=matched[1][0]):
            return matched[0][1]
    return None

def predict(rows):
    return np.array(["ABCDE"[np.argmax(r["logits"])] for r in rows])
edge,cloud = predict(edge_rows),predict(cloud_rows)
gold=np.array([next(o[0] for o in c["options"].splitlines() if o[3:]==c["correct"]) for c in cases])
lookup_answers=np.array([lookup(c) or "" for c in cases])
date=np.array([c["kind"]=="cc-date" for c in cases])
for name, headers, unique in (
    ("all_mentions", None, False),
    ("assessment_only", {"ASSESSMENT AND PLAN"}, False),
    ("hpi_or_assessment", {"HISTORY OF PRESENT ILLNESS", "ASSESSMENT AND PLAN"}, False),
    ("hpi_or_assessment_unique", {"HISTORY OF PRESENT ILLNESS", "ASSESSMENT AND PLAN"}, True),
):
    predictions = np.array([lookup(c, headers, unique) or "" for c in cases])
    covered = ~date & (predictions != "")
    supported = covered & (predictions == gold)
    edge_correct = edge == gold
    print(json.dumps({"policy":name,"diagnosis_items":int((~date).sum()),
                      "lookup_answered":int(covered.sum()),"lookup_correct":int(supported.sum()),
                      "edge_correct_on_covered":int((covered & edge_correct).sum()),
                      "hybrid_diagnosis_accuracy":float(np.where(covered,supported,edge_correct)[~date].mean())}))

"""Lock unused Asclepius patients without answer-based selection."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kg_selector.mention_grounding import sha256

SOURCE_REVISION = "52af6897eb1bf275a8937ae54bf42da381fe9421"
SOURCE_SHA256 = "083b1b3531ad5865bcac23250ec04a532b70df8ff534b8aa9bee87b04cf97c84"
TASKS = {"Question Answering": "patient_fact", "Relation Extraction": "relation",
         "Temporal Information Extraction": "timeline", "Abbreviation Expansion": "terminology"}
SALT = "20261110-mention-confirmation:"


def note_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def draw(rows, excluded_ids, excluded_notes, per_cell):
    pools = defaultdict(list)
    dropped = Counter()
    for r in rows:
        pid = str(r["patient_id"])
        if pid in excluded_ids or note_hash(r["note"]) in excluded_notes:
            dropped["prior_patient_or_exact_note"] += 1
            continue
        if r["task"] not in TASKS or not 100 <= len(r["note"]) <= 4000 or int(pid) <= 21096:
            dropped["task_length_or_training_band"] += 1
            continue
        qtype = TASKS[r["task"]]
        band = "main" if int(pid) <= 110000 else "shift"
        pools[band, qtype].append({**r, "patient_id": pid, "qtype": qtype, "band": band})
    chosen, ids, notes = [], set(), set()
    for cell in sorted(pools):
        n = 0
        for r in sorted(pools[cell], key=lambda r: hashlib.sha256((SALT+r["patient_id"]).encode()).hexdigest()):
            h = note_hash(r["note"])
            if r["patient_id"] in ids or h in notes:
                continue
            chosen.append(r); ids.add(r["patient_id"]); notes.add(h); n += 1
            if n == per_cell:
                break
        if n != per_cell:
            raise ValueError(f"not enough unused patients in {cell}: {n}")
    if len(pools) != 8:
        raise ValueError("missing question-type/ID-band cells")
    return chosen, {"eligible": {"/".join(k):len(v) for k,v in pools.items()}, "dropped":dict(dropped)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    a = p.parse_args()
    if sha256(a.csv) != SOURCE_SHA256:
        raise ValueError("Asclepius source hash mismatch")
    output = ROOT/"data/kg_mention_confirmation.jsonl"
    lock = ROOT/"data/kg_mention.lock.json"
    if output.exists() or lock.exists():
        raise FileExistsError("mention cohort already locked")
    excluded_path = ROOT/"data/mention_excluded_patient_ids.txt"
    excluded = set(excluded_path.read_text().split())
    historical = [ROOT/"data"/f"menu_{role}.jsonl" for role in ("calibration", "test", "shift")]
    hashes = {note_hash(json.loads(line)["note"]) for path in historical for line in path.read_text().splitlines()}
    with a.csv.open(newline="") as f:
        rows, report = draw(csv.DictReader(f), excluded, hashes, 250)
    with output.open("x") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    development = ROOT/"data/kg_refine_development.jsonl"
    info = {"source": {"dataset":"starmpcc/Asclepius-Synthetic-Clinical-Notes", "revision":SOURCE_REVISION,
                       "csv_sha256":SOURCE_SHA256}, "sampling_salt":SALT,
            "selection":"250 per question type and ID band, deterministic SHA256 order; no answer alignment filter",
            "excluded_patients":len(excluded), "excluded_ids_sha256":sha256(excluded_path),
            "note_deduplication":"Whitespace-normalized exact notes against prior menu data and within new cohort; article-family separation unavailable",
            "sets":{"development":{"path":str(development.relative_to(ROOT)),"sha256":sha256(development),"patients":400},
                    "confirmation":{"path":str(output.relative_to(ROOT)),"sha256":sha256(output),"patients":len(rows)}}, **report}
    with lock.open("x") as f:
        json.dump(info,f,indent=2)
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()

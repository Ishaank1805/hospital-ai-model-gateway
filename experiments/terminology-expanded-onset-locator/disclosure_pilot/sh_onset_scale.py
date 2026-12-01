"""Held-out scale test of the frozen problem-list onset locator (onset_exact.py rule, unchanged).
All Synthetic Hospital v1.3 patients except the 160 pilot-cohort patients; every active diagnosis whose
first encounter is in the record and whose patient has >=5 distinct chief complaints becomes a cc-dx item
(options: gold complaint + 4 other complaints of the same patient, seeded). CPU only, no model."""
import glob
import gzip
import json
import os
import random
import re
import sqlite3
import sys
import types

import numpy as np

# CPU only: helper modules import model classes at module level; no model is loaded here.
sys.modules.setdefault("transformers", types.SimpleNamespace(AutoModelForImageTextToText=None, AutoTokenizer=None))

from date_replay import SEPARATOR
from edge_diagnosis import COMPLAINT
from edge_encounter import encounters
from edge_onset import pmh, onset

SEED = 20261122


def build_items():
    db_path, = glob.glob(os.path.expanduser("~/tah/datasets/synthetic-hospital/*/benchmark_v1.3.db"))
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    with gzip.open("cohort.jsonl.gz", "rt") as s:
        pilot = {json.loads(l)["patient_id"] for l in s}
    rng = random.Random(SEED)
    items = []
    for pid, gt, split in db.execute("select patient_id, ground_truth, split from benchmark_ground_truth "
                                     "where task='patient_diagnosis' order by patient_id"):
        if str(pid) in pilot:
            continue
        encs = list(db.execute("select encounter_id, encounter_date, encounter_type, department, note_text, "
                               "chief_complaint from longitudinal_encounters where patient_id=? order by encounter_order",
                               (pid,)))
        cc = {e: " ".join(c.split()) for e, *_, c in encs}
        if len(set(cc.values())) < 5:
            continue
        docs = SEPARATOR.join(f"Encounter date: {d}\nType: {t}\nDepartment: {dep}\n\n{n}" for _, d, t, dep, n, _ in encs)
        for a in json.loads(gt)["active_diagnoses"]:
            e = a["first_encounter_id"]
            if e not in cc:
                continue
            opts = [cc[e]] + rng.sample(sorted(set(cc.values()) - {cc[e]}), 4)
            rng.shuffle(opts)
            items.append({"patient_id": str(pid), "split": split, "name": a["display_name"], "did": a["diagnosis_id"], "documents": docs,
                          "gold": "ABCDE"[opts.index(cc[e])], "options": opts, "n_enc": len(encs)})
    return items


def main():
    items = build_items()
    print(json.dumps({"patients": len({i["patient_id"] for i in items}), "items": len(items)}), flush=True)

    rows = []
    for it in items:
        needle = re.compile(r"(?<!\w)" + re.escape(it["name"]) + r"(?!\w)", re.I)
        notes = encounters({"documents": it["documents"]})
        date = onset(notes, [bool(needle.search(pmh(n))) for _, n in notes])
        found = next((COMPLAINT.search(n)[1].strip() for d, n in notes if d == date and COMPLAINT.search(n)), None)
        match = [l for l, o in zip("ABCDE", it["options"]) if found and " ".join(o.split()) == " ".join(found.split())]
        pick = match[0] if len(match) == 1 else None
        rows.append({"patient_id": it["patient_id"], "split": it["split"], "located": pick is not None,
                     "correct": pick == it["gold"], "literal_anywhere": bool(needle.search(it["documents"]))})

    pids = sorted({r["patient_id"] for r in rows})
    by_p = {p: [i for i, r in enumerate(rows) if r["patient_id"] == p] for p in pids}
    loc = np.array([r["located"] for r in rows]); cor = np.array([r["correct"] for r in rows])
    boot = np.random.default_rng(SEED)
    stats = []
    for _ in range(2000):  # patient-clustered bootstrap
        idx = np.concatenate([by_p[p] for p in boot.choice(pids, len(pids))])
        stats.append((loc[idx].mean(), cor[idx].sum() / max(loc[idx].sum(), 1), cor[idx].mean()))
    lo, hi = np.quantile(np.array(stats), [.025, .975], axis=0)
    report = lambda m: {"n": int(m.sum()), "coverage": float(loc[m].mean()),
                        "precision_when_located": float(cor[m].sum() / max(loc[m].sum(), 1)),
                        "accuracy_if_unlocated_wrong": float(cor[m].mean())}
    print(json.dumps({"all": report(np.ones(len(rows), bool)),
                      "ci95": {"coverage": [lo[0], hi[0]], "precision": [lo[1], hi[1]], "accuracy": [lo[2], hi[2]]}}))
    for s in sorted({r["split"] for r in rows}):
        print(json.dumps({"split": s, **report(np.array([r["split"] == s for r in rows]))}))
    lit = np.array([r["literal_anywhere"] for r in rows])
    print(json.dumps({"literal_name_in_chart": report(lit), "no_literal_name": report(~lit)}))
    with open("onset-scale.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()

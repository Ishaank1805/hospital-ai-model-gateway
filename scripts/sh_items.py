"""Exact-answer questions from Synthetic Hospital v1.3 ground truth (github.com/sparkcpark/synthetic_hospital,
revision 911f34c4; benchmark_v1.3.db, sha256 8fb8eb11...). Items use the LongHealth item format so the same
prompt, cut, scoring and evidence recall apply. Deterministic given SEED. Only public and heldout patients.

  presence  "Which of the following conditions has been diagnosed in this patient?" Gold: one active diagnosis.
            Distractors: four diagnoses of the same category that are not among the patient's active diagnoses,
            primary diagnoses or comorbidities and whose names do not appear in the record.
  date      "On which date was <diagnosis> first documented?" Options: five of the patient's encounter dates,
            gold = the ground truth's first_encounter_date. Needs at least five distinct encounter dates.
Evidence = the note of the diagnosis's first encounter.
"""
import json, random, sqlite3, sys

SEED = 20261120
N_PRESENCE, N_DATE = 250, 150
DB_SHA256 = "8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb"
SEPARATOR = "\n\n-------------- NEW DOCUMENT --------------\n\n"  # lh_common.SEPARATOR


def build(db_path, splits=("public", "heldout"), seed=SEED, exclude=()):
    """exclude: patient ids to skip (e.g. those already used in an earlier round)."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rng = random.Random(seed)
    exclude = {str(p) for p in exclude}
    by_cat, name_of = {}, {}
    for did, name, cat in db.execute("select diagnosis_id, display_name, category from diagnoses"):
        name_of[did] = name
        by_cat.setdefault(cat, []).append(did)
    cat_of = {d: c for c, ds in by_cat.items() for d in ds}
    presence, date = [], []
    for pid, gt in db.execute("select patient_id, ground_truth from benchmark_ground_truth where task='patient_diagnosis' "
                              f"and split in ({','.join('?' * len(splits))}) order by patient_id", splits):
        if str(pid) in exclude:
            continue
        active = json.loads(gt)["active_diagnoses"]
        encs = list(db.execute("select encounter_id, encounter_date, encounter_type, department, note_text from "
                               "longitudinal_encounters where patient_id=? order by encounter_order", (pid,)))
        docs = [f"Encounter date: {d}\nType: {t}\nDepartment: {dep}\n\n{n}" for _, d, t, dep, n in encs]
        text = SEPARATOR.join(docs)
        note = {e: n for e, _, _, _, n in encs}
        prof = db.execute("select primary_diagnoses, comorbidities from longitudinal_patients where patient_id=?", (pid,)).fetchone()
        own = {a["diagnosis_id"] for a in active} | {n.lower() for n in json.dumps(prof).lower().split('"') if len(n) > 3}
        for a in active:
            did = a["diagnosis_id"]
            pool = [d for d in by_cat.get(cat_of.get(did), []) if d != did and d not in own
                    and name_of[d].lower() not in own and name_of[d].lower() not in text.lower()]
            base = {"patient_id": str(pid), "documents": text, "evidence": [note.get(a["first_encounter_id"], "")]}
            if len(pool) >= 4:
                opts = [name_of[did]] + [name_of[d] for d in rng.sample(sorted(pool), 4)]
                presence.append({**base, "kind": "presence", "correct": name_of[did], "opts": opts,
                                 "question": "Which of the following conditions has been diagnosed in this patient?"})
            dates = sorted({d for _, d, _, _, _ in encs})
            if len(dates) >= 5 and a["first_encounter_date"] in dates:
                others = [d for d in dates if d != a["first_encounter_date"]]
                date.append({**base, "kind": "date", "correct": a["first_encounter_date"],
                             "opts": [a["first_encounter_date"]] + rng.sample(others, 4),
                             "question": f"On which date was {a['display_name']} first documented for this patient?"})
    items = []
    for pool, n in ((presence, N_PRESENCE), (date, N_DATE)):
        for k, it in enumerate(rng.sample(pool, min(n, len(pool)))):
            opts = it.pop("opts"); rng.shuffle(opts)
            items.append({**it, "id": f"SH:{it['kind']}:{it['patient_id']}:{k}", "task": "T1",
                          "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", opts))})
    return items, {"presence_pool": len(presence), "date_pool": len(date)}


if __name__ == "__main__":
    items, pools = build(sys.argv[1])
    import statistics as st
    print(json.dumps(pools), len(items), "items;", len({i["patient_id"] for i in items}), "patients;",
          "median words", st.median(len(i["documents"].split()) for i in items))
    for it in items[:2] + items[-2:]:
        print(it["id"], "|", it["question"], "|", it["options"].replace("\n", " ; "), "| gold:", it["correct"])
    assert all(sum(1 for l in i["options"].splitlines() if l[3:] == i["correct"]) == 1 for i in items)

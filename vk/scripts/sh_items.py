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


def complaints(db_path, n_each=200, seed=SEED + 2):
    """Round 13: chief-complaint questions whose five options are all chief complaints from the same patient's record,
    so no option can be ruled out by its absence. One item per patient, all splits (the patients' other questions were
    used before; these questions are new).
      cc-date  "What was the chief complaint at this patient's encounter on <date>?" (encounter with a unique date)
      cc-dx    "What was the chief complaint at the encounter where <diagnosis> was first documented?"
    """
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rng = random.Random(seed)
    pats = list(db.execute("select patient_id, ground_truth from benchmark_ground_truth where task='patient_diagnosis' order by patient_id"))
    rng.shuffle(pats)
    items, need = [], {"cc-date": n_each, "cc-dx": n_each}
    for pid, gt in pats:
        encs = list(db.execute("select encounter_id, encounter_date, encounter_type, department, note_text, chief_complaint "
                               "from longitudinal_encounters where patient_id=? order by encounter_order", (pid,)))
        cc = {e: " ".join(c.split()) for e, *_, c in encs}
        if len(set(cc.values())) < 5:
            continue
        text = SEPARATOR.join(f"Encounter date: {d}\nType: {t}\nDepartment: {dep}\n\n{n}" for _, d, t, dep, n, _ in encs)
        ndate = {}
        for _, d, *_ in encs:
            ndate[d] = ndate.get(d, 0) + 1
        cand = {"cc-date": [(e, f"What was the chief complaint at this patient's encounter on {d}?")
                            for e, d, *_ in encs if ndate[d] == 1],
                "cc-dx": [(a["first_encounter_id"], f"What was the chief complaint at the encounter where {a['display_name']} "
                           "was first documented for this patient?") for a in json.loads(gt)["active_diagnoses"]
                          if a["first_encounter_id"] in cc]}
        kinds = [k for k in sorted(need, key=lambda k: -need[k]) if need[k] and cand[k]]
        if not kinds:
            continue
        kind = kinds[0]
        e, q = rng.choice(cand[kind])
        opts = [cc[e]] + rng.sample(sorted(set(cc.values()) - {cc[e]}), 4)
        rng.shuffle(opts)
        need[kind] -= 1
        note = next(n for x, _, _, _, n, _ in encs if x == e)
        items.append({"id": f"SH:{kind}:{pid}:0", "task": "T1", "kind": kind, "patient_id": str(pid), "documents": text,
                      "evidence": [note], "question": q, "correct": cc[e],
                      "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", opts))})
        if not any(need.values()):
            break
    assert not any(need.values()), need
    return items


def multi(db_path, n_patients=100, per=10, min_q=8, seed=SEED + 3):
    """Round 16: many questions per patient, mixing the four templates (presence, date, cc-date, cc-dx) round-robin
    in a seeded kind order; patients with at least min_q possible questions, all splits, seeded sample. Questions
    identical to a round-13 question are skipped (these patients' other questions may have been used before)."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rng = random.Random(seed)
    used = {(it["patient_id"], it["question"]) for it in complaints(db_path)}
    by_cat, name_of = {}, {}
    for did, name, cat in db.execute("select diagnosis_id, display_name, category from diagnoses"):
        name_of[did] = name
        by_cat.setdefault(cat, []).append(did)
    cat_of = {d: c for c, ds in by_cat.items() for d in ds}
    pats = list(db.execute("select patient_id, ground_truth from benchmark_ground_truth where task='patient_diagnosis' order by patient_id"))
    rng.shuffle(pats)
    out = []
    for pid, gt in pats:
        encs = list(db.execute("select encounter_id, encounter_date, encounter_type, department, note_text, chief_complaint "
                               "from longitudinal_encounters where patient_id=? order by encounter_order", (pid,)))
        text = SEPARATOR.join(f"Encounter date: {d}\nType: {t}\nDepartment: {dep}\n\n{n}" for _, d, t, dep, n, _ in encs)
        note = {e: n for e, _, _, _, n, _ in encs}
        cc = {e: " ".join(c.split()) for e, *_, c in encs}
        prof = db.execute("select primary_diagnoses, comorbidities from longitudinal_patients where patient_id=?", (pid,)).fetchone()
        active = json.loads(gt)["active_diagnoses"]
        own = {a["diagnosis_id"] for a in active} | {n.lower() for n in json.dumps(prof).lower().split('"') if len(n) > 3}
        dates = sorted({d for _, d, *_ in encs})
        ndate = {d: sum(x == d for _, x, *_ in encs) for d in dates}
        cand = {"presence": [], "date": [], "cc-date": [], "cc-dx": []}
        for a in active:
            did = a["diagnosis_id"]
            pool = [d for d in by_cat.get(cat_of.get(did), []) if d != did and d not in own
                    and name_of[d].lower() not in own and name_of[d].lower() not in text.lower()]
            if len(pool) >= 4:
                cand["presence"].append(("Which of the following conditions has been diagnosed in this patient?", name_of[did],
                                         [name_of[d] for d in rng.sample(sorted(pool), 4)], a["first_encounter_id"]))
            if len(dates) >= 5 and a["first_encounter_date"] in dates:
                cand["date"].append((f"On which date was {a['display_name']} first documented for this patient?", a["first_encounter_date"],
                                     rng.sample([d for d in dates if d != a["first_encounter_date"]], 4), a["first_encounter_id"]))
            if len(set(cc.values())) >= 5 and a["first_encounter_id"] in cc:
                g = cc[a["first_encounter_id"]]
                cand["cc-dx"].append((f"What was the chief complaint at the encounter where {a['display_name']} was first documented "
                                      "for this patient?", g, rng.sample(sorted(set(cc.values()) - {g}), 4), a["first_encounter_id"]))
        if len(set(cc.values())) >= 5:
            for e, d, *_ in encs:
                if ndate[d] == 1:
                    cand["cc-date"].append((f"What was the chief complaint at this patient's encounter on {d}?", cc[e],
                                            rng.sample(sorted(set(cc.values()) - {cc[e]}), 4), e))
        for k in cand:
            cand[k] = [c for c in cand[k] if (str(pid), c[0]) not in used and len({c[1], *c[2]}) == 5]
            # presence questions share one wording: at most two per patient
            rng.shuffle(cand[k])
        cand["presence"], cand["cc-date"] = cand["presence"][:2], cand["cc-date"][:4]  # cc-date is at ceiling (round 13)
        kinds = sorted(cand); rng.shuffle(kinds)
        picked, seen = [], set()
        while len(picked) < per and any(cand[k] for k in kinds):
            for k in kinds:
                while cand[k] and len(picked) < per:
                    c = cand[k].pop()
                    if c[0] not in seen:
                        seen.add(c[0]); picked.append((k, c)); break
        if len(picked) < min_q:
            continue
        for j, (k, (q, gold, distract, e)) in enumerate(picked):
            opts = [gold] + distract; rng.shuffle(opts)
            out.append({"id": f"SH:m:{k}:{pid}:{j}", "task": "T1", "kind": k, "patient_id": str(pid), "documents": text,
                        "evidence": [note.get(e, "")], "question": q, "correct": gold,
                        "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", opts))})
        if len({it["patient_id"] for it in out}) == n_patients:
            break
    assert len({it["patient_id"] for it in out}) == n_patients, len({it["patient_id"] for it in out})
    return out


if __name__ == "__main__":
    if sys.argv[2:] == ["multi"]:
        its = multi(sys.argv[1])
        from collections import Counter
        print(len(its), "items;", len({i["patient_id"] for i in its}), "patients;", Counter(i["kind"] for i in its),
              "; per patient", Counter(Counter(i["patient_id"] for i in its).values()))
        assert len({i["id"] for i in its}) == len(its)
        assert all(sum(l[3:] == i["correct"] for l in i["options"].splitlines()) == 1 for i in its)
        raise SystemExit(0)
    if sys.argv[2:] == ["complaints"]:
        its = complaints(sys.argv[1])
        low = lambda s: " ".join(s.split()).lower()
        assert len({i["patient_id"] for i in its}) == len(its) == 400
        assert all(low(l[3:]) in low(i["documents"]) for i in its for l in i["options"].splitlines()), "an option is absent"
        assert all(sum(l[3:] == i["correct"] for l in i["options"].splitlines()) == 1 for i in its)
        for it in its[:2]:
            print(it["id"], "|", it["question"], "|", it["options"].replace("\n", " ; "), "| gold:", it["correct"])
        raise SystemExit(0)
    items, pools = build(sys.argv[1])
    import statistics as st
    print(json.dumps(pools), len(items), "items;", len({i["patient_id"] for i in items}), "patients;",
          "median words", st.median(len(i["documents"].split()) for i in items))
    for it in items[:2] + items[-2:]:
        print(it["id"], "|", it["question"], "|", it["options"].replace("\n", " ; "), "| gold:", it["correct"])
    assert all(sum(1 for l in i["options"].splitlines() if l[3:] == i["correct"]) == 1 for i in items)

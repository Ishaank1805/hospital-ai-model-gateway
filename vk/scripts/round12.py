"""Round 12 (blind-review fixes F1, F2, M1): redacted disclosure and option-free contrast retrieval.

Datasets: LongHealth order 0 (round-3 local answers, round-5 confidences, round-3 drafts) and the round-10 Synthetic
Hospital set. Local answers are reused; only the cloud 9B runs. Per item:
  C-whole-red   whole record, redacted (de-identify-then-send baseline)
  C-gate-red    the 5% draft cut, redacted
  C-con-red     if local != C-gate-red (and local not confident): the 20% contrast cut, redacted
  F-gate        if local != the unredacted 5%-cut answer (and not confident): a short free-text answer from the 5% cut,
                question only, no options
  C-cfree@0.2   then: the 20% cut searched with question + local top candidate + F-gate (no option text), MCQ answer
Redaction: the patient's known name and birth date (LongHealth metadata), provider names ("Dr. First Last"), and every
date shifted by one per-patient offset (scripts/dateshift.py) in payload, question and options.
SHARD="k/n" makes a process handle items[k::n] end to end into cloud-shard{k}.jsonl; a later pass merges.
"""
import calendar, json, re

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import lh_common as L
import round8 as R8
import dateshift as DS
import cascade_conf as CC

R = R8.R
TAU = 0.95
PROVIDER = re.compile(r"\bDr\.? [A-Z][a-z]+(?: [A-Z][a-z]+)?")
FREE_SYSTEM = "Answer the clinician's question from the excerpt in one short phrase. If the excerpt does not say, give your best guess."


def dob_forms(b):
    m, d, y = b[:10].split("/") if "/" in b[:10] else (b[5:7], b[8:10], b[:4])
    return {f"{d}.{m}.{y}", f"{m}/{d}/{y}", f"{y}-{m}-{d}", f"{calendar.month_name[int(m)]} {int(d)}, {y}"}


def redactor(item, patient):
    names = patient["name"].split() if patient else []
    dobs = dob_forms(patient["birthday"]) if patient else set()
    days = DS.offset_days(item["patient_id"])

    def red(text):
        for f in dobs:
            text = text.replace(f, "[DOB]")
        for n in names:
            text = re.sub(rf"\b{re.escape(n)}\b", "[PATIENT]", text)
        return DS.shift(PROVIDER.sub("Dr. [PROVIDER]", text), days)
    return red


def redacted_item(item, red):
    return {**item, "question": red(item["question"]), "options": red(item["options"])}


def run(sets, out, Engine):
    """sets: [(name, items, local, conf, drafts, plain_gate_answers, plain_whole_answers, bench_or_None)]"""
    shard = DR.os.environ.get("SHARD")
    if not shard:
        done = {}
        for f in sorted(out.glob("cloud*.jsonl")):
            done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
        (out / "cloud.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
        print(f"round 12: merged {len(done)} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    path = out / f"cloud-shard{k}.jsonl"
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    for name, items, local, conf, drafts, plain, whole, bench in sets:
        items = items[k::n]
        rows = {r["item"]["id"]: r for r in ({**x, "item": it} for x, it in zip(
            CC.rows_for(name, items, local, plain, whole, drafts, conf), items))}
        prep = {}
        for it in items:
            red = redactor(it, bench[it["patient_id"]] if bench else None)
            q = it["question"] + "\n" + drafts[it["id"]]["text"]
            prep[it["id"]] = (red, redacted_item(it, red), R8.cuts(it, q, (0.05,))[0.05])
        jobs = []
        for it in items:
            red, rit, gate = prep[it["id"]]
            jobs += [(f"{it['id']}|C-whole-red", L.qa_messages(red(it["documents"]), rit), DR.ANSWER_TOKENS),
                     (f"{it['id']}|C-gate-red", L.qa_messages(red(gate), rit), DR.ANSWER_TOKENS)]
            r = rows[it["id"]]
            if r["conf"] < TAU and r["L"] != r["gate"]:  # escalated under the unredacted policy: free-text answer, no options
                jobs.append((f"{it['id']}|F-gate", [{"role": "system", "content": FREE_SYSTEM},
                             {"role": "user", "content": f"Excerpt:\n{gate}\n\nQuestion: {it['question']}"}], 40))
        ans = DR.generate(cloud, jobs, path, f"{name} phase 1")
        jobs = []
        for it in items:
            red, rit, _ = prep[it["id"]]; r = rows[it["id"]]
            if r["conf"] >= TAU:
                continue
            g = L.choice(ans[f"{it['id']}|C-gate-red"]["text"])
            if r["L"] != g:
                con = it["question"] + "\n" + R8.option_text(it, r["L"]) + "\n" + R8.option_text(it, g)
                jobs.append((f"{it['id']}|C-con-red", L.qa_messages(red(R8.cuts(it, con, (0.2,))[0.2]), rit), DR.ANSWER_TOKENS))
            if f"{it['id']}|F-gate" in ans:
                top = next((l.strip(" -*0123456789.") for l in drafts[it["id"]]["text"].splitlines() if l.strip()), "")
                q = it["question"] + "\n" + top + "\n" + ans[f"{it['id']}|F-gate"]["text"]
                jobs.append((f"{it['id']}|C-cfree@0.2", L.qa_messages(R8.cuts(it, q, (0.2,))[0.2], it), DR.ANSWER_TOKENS))
        DR.generate(cloud, jobs, path, f"{name} phase 2")
    print("round 12 shard done", flush=True)


def sets_for(db):
    import sh_items
    rd = CC.rd
    bench = L.load_benchmark(DR.DATA)
    lh = L.build_items(bench, ("T1",))
    used = {it["patient_id"] for it in sh_items.build(db, splits=("train",))[0]}
    sh = sh_items.build(db, splits=("train",), seed=sh_items.SEED + 1, exclude=used)[0]
    return [("LH0", lh, rd(R / "round3/local-whole.jsonl"), rd(R / "round5/conf.jsonl"), rd(R / "round3/drafts.jsonl"),
             rd(R / "round3/cloud.jsonl"), rd(R / "main/cloud.jsonl"), bench),
            ("SH10", sh, rd(R / "round10/local-whole.jsonl"), rd(R / "round10/local-whole.jsonl"), rd(R / "round10/drafts.jsonl"),
             rd(R / "round10/cloud.jsonl"), rd(R / "round10/cloud.jsonl"), None)]


if __name__ == "__main__":  # self-check of the redactor on a LongHealth-like header
    red = redactor({"patient_id": "patient_01"}, {"name": "Anna Sample", "birthday": "1970-01-01 00:00:00"})
    s = red("Mrs. Anna Sample, born on 01.01.1970, seen 01/02/2017 by Dr. Robert Taylor. Sample was discharged.")
    assert "Anna" not in s and "Sample" not in s and "01.01.1970" not in s and "Robert" not in s and "01/02/2017" not in s, s
    print("ok:", s)

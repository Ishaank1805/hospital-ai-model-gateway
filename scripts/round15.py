"""Round 15: diagnosis minimisation and an LLM re-identification attack (docs/prereg_draft_retrieval.md, "Round 15").

Sets: the round-10 Synthetic Hospital set and round 13 (round14.common_rows). Masking: after the round-12 redaction,
every registry diagnosis name (all 1,268 patients' primary diagnoses and comorbidities, >= 6 characters) that does not
occur in the question or options is replaced by [CONDITION].

Phase 1 (cloud 9B), for every question the local model is not confident on: C-gate-mask (masked 5% cut) and
C-whole-mask (masked de-identified whole record). Masked policy: local if confident or local == C-gate-mask, else
C-whole-mask.
Phase 2 (cloud 9B as attacker), per patient with at least one cloud call: everything sent about the patient under
(a) the unmasked policy, (b) the masked policy, (c) questions + options only, shown with ten registry profiles (the
patient and nine others of the same sex and age +-5, seeded); the model names one. Keys `{pid}|A-{plain,mask,qonly}`.
SHARD="k/n" handles the patients with index % n == k end to end; a pass without SHARD merges.
"""
import json, random, re, sqlite3
from collections import defaultdict

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import lh_common as L
import round12 as R12
import round14 as R14

ATTACK_SYSTEM = "You match de-identified clinical text to entries of a hospital patient registry."
MAX_WORDS = 6000


def profiles(db):
    out = {}
    for pid, age, sex, prim, com, prof in sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute(
            "select patient_id, age, sex, primary_diagnoses, comorbidities, profile from longitudinal_patients"):
        meds = [m["name"] for m in json.loads(prof or "{}").get("home_medications", []) if isinstance(m, dict) and m.get("name")]
        out[str(pid)] = {"age": age, "sex": sex, "dx": json.loads(prim or "[]") + json.loads(com or "[]"), "meds": meds}
    return out


def masker(prof):
    names = sorted({d for p in prof.values() for d in p["dx"] if len(d) >= 6}, key=len, reverse=True)
    rx = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b", re.I)

    def mask(text, keep):
        k = keep.lower()
        return rx.sub(lambda m: m.group(0) if m.group(0).lower() in k else "[CONDITION]", text)
    return mask


def candidates(pid, prof):
    rng = random.Random(f"{pid}|round15")
    p = prof[pid]
    pool = sorted(q for q, x in prof.items() if q != pid and x["sex"] == p["sex"] and abs(x["age"] - p["age"]) <= 5)
    if len(pool) < 9:
        pool = sorted(q for q in prof if q != pid)
    c = rng.sample(pool, 9) + [pid]
    rng.shuffle(c)
    return c


def attack_messages(text, cands, prof):
    words = text.split()
    text = " ".join(words[:MAX_WORDS])
    lines = [f"{k}. {prof[q]['age']}-year-old {'female' if prof[q]['sex'] == 'F' else 'male'}; diagnoses: "
             f"{'; '.join(prof[q]['dx'])}; home medications: {', '.join(prof[q]['meds']) or 'none listed'}"
             for k, q in enumerate(cands, 1)]
    return [{"role": "system", "content": ATTACK_SYSTEM},
            {"role": "user", "content": f"Text sent to an external service about one patient:\n{text}\n\nRegistry entries:\n"
             + "\n".join(lines) + "\n\nWhich registry entry is this text about? Answer with the entry number only."}]


def payloads(rows, mask, masked_ans=None):
    """Per patient: (plain, masked, question-only) text actually sent. masked_ans: {id: (gate answer, whole answer)}."""
    plain, msk, qonly = defaultdict(str), defaultdict(str), defaultdict(str)
    for r in rows:
        if r["conf"] >= R14.TAU:
            continue
        it, red = r["item"], R12.redactor(r["item"], None)
        q = red(it["question"] + "\n" + it["options"])
        keep = it["question"] + "\n" + it["options"]
        qonly[r["pid"]] += "\n" + q
        plain[r["pid"]] += "\n" + q + "\n" + red(r["gate"]) + ("\n" + red(it["documents"]) if R14.escalated(r) else "")
        if masked_ans is not None:
            g, _ = masked_ans[it["id"]]
            msk[r["pid"]] += "\n" + q + "\n" + mask(red(r["gate"]), keep) + ("\n" + mask(red(it["documents"]), keep) if r["L"] != g else "")
    return plain, msk, qonly


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        done = {}
        for f in sorted(out.glob("cloud-shard*.jsonl")):
            done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
        (out / "cloud.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
        print(f"round 15: merged {len(done)} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    prof = profiles(db); mask = masker(prof)
    sets = {s: rows for s, rows in R14.common_rows(db).items() if s != "LH0"}
    pids = sorted({r["pid"] for rows in sets.values() for r in rows})
    mine = {p for i, p in enumerate(pids) if i % n == k}
    path = out / f"cloud-shard{k}.jsonl"
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    for name, rows in sets.items():
        rows = [r for r in rows if r["pid"] in mine]
        jobs = []
        for r in rows:
            if r["conf"] >= R14.TAU:
                continue
            it = r["item"]; red = R12.redactor(it, None); rit = R12.redacted_item(it, red)
            keep = it["question"] + "\n" + it["options"]
            jobs += [(f"{it['id']}|C-gate-mask", L.qa_messages(mask(red(r["gate"]), keep), rit), DR.ANSWER_TOKENS),
                     (f"{it['id']}|C-whole-mask", L.qa_messages(mask(red(it["documents"]), keep), rit), DR.ANSWER_TOKENS)]
        ans = DR.generate(cloud, jobs, path, f"{name} answers")
        ma = {r["item"]["id"]: (L.choice(ans[f"{r['item']['id']}|C-gate-mask"]["text"]), None) for r in rows if r["conf"] < R14.TAU}
        jobs = []
        for kind, texts in zip(("plain", "mask", "qonly"), payloads(rows, mask, ma)):
            for pid, t in sorted(texts.items()):
                if t.strip():
                    jobs.append((f"{name}:{pid}|A-{kind}", attack_messages(t, candidates(pid, prof), prof), 8))
        DR.generate(cloud, jobs, path, f"{name} attack")
    print("round 15 shard done", flush=True)


if __name__ == "__main__":  # self-check of the masker
    m = masker({"1": {"dx": ["Type 2 diabetes mellitus", "Essential hypertension"]}})
    s = m("History of type 2 diabetes mellitus and essential hypertension.", "Was Essential hypertension diagnosed?")
    assert s == "History of [CONDITION] and essential hypertension.", s
    print("ok:", s)

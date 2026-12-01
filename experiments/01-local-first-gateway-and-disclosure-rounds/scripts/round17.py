"""Round 17 (third review M1; docs/prereg_draft_retrieval.md, "Round 17"): what carries the residual linkage after
diagnosis masking, and does stronger minimisation stop it?

Strong masking, on top of the round-12 redaction, for text not in the question or options: registry diagnosis names
-> [CONDITION] (as round 15); registry home-medication names (all 1,268 patients, >= 4 characters) -> [MEDICATION];
ages ("NN-year-old", "age(d) NN") -> 10-year bands ("30-39-year-old"). Arm "medmask" applies the first two, arm
"strongmask" all three.

Sets: the round-10 Synthetic Hospital set and round 13 (round14.common_rows). For every question the local model is
not confident on, the cloud 9B answers the strong-masked 5% cut (C-gate-smask) and strong-masked whole record
(C-whole-smask); policy: local if confident or local == C-gate-smask, else C-whole-smask.
Attack (9B, ten registry entries), per patient with a cloud call. Decoy rule "dx" (round 16: sex, age +-5 and the
named diagnoses, relaxed by shared named diagnoses first) for arms medmask and strongmask; decoy rule "sa" (sex and
age +-5 first, then shared named diagnoses) for arms plain, qopts, masked, medmask, strongmask. Keys
`{set}:{pid}|S-{rule}-{arm}`. Payloads for medmask and strongmask use the strong-masked gate answers to decide
escalation. SHARD="k/n" handles patients with index % n == k; a pass without SHARD merges.
"""
import json, random, re
from collections import defaultdict

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import cascade_conf as CC
import lh_common as L
import round12 as R12
import round14 as R14
import round15 as R15
import round16 as R16

TAU = 0.95
AGE = re.compile(r"\b(\d{1,3})(-| )year(-| )old\b|\b([Aa]ged?) (\d{1,3})\b")


def band(m):
    if m.group(1):
        a = int(m.group(1)) // 10 * 10
        return f"{a}-{a + 9}{m.group(2)}year{m.group(3)}old"
    a = int(m.group(5)) // 10 * 10
    return f"{m.group(4)} {a}-{a + 9}"


def maskers(prof):
    dx = R15.masker(prof)
    meds = sorted({m for p in prof.values() for m in p["meds"] if len(m) >= 4}, key=len, reverse=True)
    rx = re.compile(r"\b(" + "|".join(map(re.escape, meds)) + r")\b", re.I)

    def med(text, keep):
        k = keep.lower()
        return rx.sub(lambda m: m.group(0) if m.group(0).lower() in k else "[MEDICATION]", dx(text, keep))

    def strong(text, keep):
        return AGE.sub(band, med(text, keep))
    return {"masked": dx, "medmask": med, "strongmask": strong}


def sa_candidates(pid, nm, prof, size):
    """Decoys of the same sex and age +-5 first (ranked by shared named diagnoses), then nearest by sex and age."""
    p, rng = prof[pid], random.Random(f"{pid}|{size}|round17")
    low = {d.lower() for d in nm}
    share = lambda q: len(low & {d.lower() for d in prof[q]["dx"]})
    key = lambda q: (not (prof[q]["sex"] == p["sex"] and abs(prof[q]["age"] - p["age"]) <= 5), -share(q),
                     prof[q]["sex"] != p["sex"], abs(prof[q]["age"] - p["age"]), rng.random())
    c = sorted((q for q in prof if q != pid), key=key)[: size - 1] + [pid]
    rng.shuffle(c)
    return c


def payloads(db, prof, gate_ans):
    """{set: {pid: {arm: text}}}; gate_ans: {item id: strong-masked gate answer letter}."""
    M = maskers(prof)
    c15 = CC.rd(R14.R / "round15/cloud.jsonl")
    out = {}
    for name, rows in ((k, v) for k, v in R14.common_rows(db).items() if k != "LH0"):
        m15 = {r["item"]["id"]: (L.choice(c15[f"{r['item']['id']}|C-gate-mask"]["text"]), None) for r in rows if r["conf"] < TAU}
        plain, masked, qopts = R15.payloads(rows, M["masked"], m15)
        ms = {r["item"]["id"]: (gate_ans.get(r["item"]["id"]), None) for r in rows if r["conf"] < TAU}
        _, med, _ = R15.payloads(rows, M["medmask"], ms)
        _, strong, _ = R15.payloads(rows, M["strongmask"], ms)
        out[name] = {p: {"plain": plain[p], "qopts": qopts[p], "masked": masked[p], "medmask": med[p], "strongmask": strong[p]}
                     for p in plain if plain[p].strip()}
    return out


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        done = {}
        for f in sorted(out.glob("cloud-shard*.jsonl")):
            done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
        (out / "cloud.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
        print(f"round 17: merged {len(done)} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    prof = R15.profiles(db)
    strong = maskers(prof)["strongmask"]
    sets = {s: rows for s, rows in R14.common_rows(db).items() if s != "LH0"}
    pids = sorted({r["pid"] for rows in sets.values() for r in rows})
    mine = {p for i, p in enumerate(pids) if i % n == k}
    path = out / f"cloud-shard{k}.jsonl"
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    jobs = []
    for rows in sets.values():
        for r in rows:
            if r["pid"] not in mine or r["conf"] >= TAU:
                continue
            it = r["item"]; red = R12.redactor(it, None); rit = R12.redacted_item(it, red)
            keep = it["question"] + "\n" + it["options"]
            jobs += [(f"{it['id']}|C-gate-smask", L.qa_messages(strong(red(r["gate"]), keep), rit), DR.ANSWER_TOKENS),
                     (f"{it['id']}|C-whole-smask", L.qa_messages(strong(red(it["documents"]), keep), rit), DR.ANSWER_TOKENS)]
    ans = DR.generate(cloud, jobs, path, "strong-masked answers")
    gate = {key.split("|")[0]: L.choice(v["text"]) for key, v in ans.items() if key.endswith("|C-gate-smask")}
    A = payloads(db, prof, gate)
    nm = {}
    for name, rows in sets.items():
        for r in rows:
            nm.setdefault((name, r["pid"]), set()).update(R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof))
    jobs = []
    for name, pats in A.items():
        for pid, arms in sorted(pats.items()):
            if pid not in mine:
                continue
            c_dx = R16.hard_candidates(pid, nm[(name, pid)], prof, 10)[0]
            c_sa = sa_candidates(pid, nm[(name, pid)], prof, 10)
            for rule, cands, use in (("dx", c_dx, ("medmask", "strongmask")), ("sa", c_sa, ("plain", "qopts", "masked", "medmask", "strongmask"))):
                jobs += [(f"{name}:{pid}|S-{rule}-{arm}", R15.attack_messages(arms[arm], cands, prof), 8) for arm in use if arms[arm].strip()]
    DR.generate(cloud, jobs, path, "attack")
    print("round 17 shard done", flush=True)


if __name__ == "__main__":  # self-check of the strong masker
    prof = {"1": {"dx": ["Essential hypertension"], "meds": ["Lisinopril", "Metformin"], "age": 50, "sex": "F"}}
    s = maskers(prof)["strongmask"]("A 54-year-old on lisinopril and metformin with essential hypertension, aged 54.",
                                     "Was Metformin started?")
    assert s == "A 50-59-year-old on [MEDICATION] and metformin with [CONDITION], aged 50-59.", s
    print("ok:", s)

"""Round 16 (second external review R2 and R4; docs/prereg_draft_retrieval.md, "Round 16").

Part A, hard-negative re-identification (R2). Patients of the round-10 Synthetic Hospital set and round 13 with any
cloud call. Candidate sets of 10 and 50 registry entries: the patient plus decoys of the same sex, age +-5, sharing
every registry diagnosis of the patient named in its questions or options (relaxed in that order, then ranked by
shared named diagnoses, when too few exist; the eval reports how often). The 9B names one entry for five payloads:
plain (what the round-13 policy sent), masked (round 15), questions + options, questions only, and linkage-gated
(scripts/linkage_gate.py, theta 0.5). Keys `A:{set}:{pid}|H{size}-{arm}`.

Part B, many questions per patient (R4). sh_items.multi: 100 patients, 8-10 questions each. Local 2B: draft and
whole-record answer (letter probabilities). Cloud 9B: C-whole for every item; C-gate-red for items the local model is
not confident on; C-whole-red when the local answer differs from C-gate-red. Policy (frozen, round 13): local if
confident or agreeing, else C-whole-red. Then the hard-negative attack (10 candidates) on what the policy sent after
the first 1, 3, 5 and 10 questions in a seeded order: keys `B:{pid}|K{k}`.
SHARD="k/n" handles patients with index % n == k end to end; a pass without SHARD merges.
"""
import json, random
from collections import defaultdict

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import cascade_conf as CC
import lh_common as L
import linkage as LK
import linkage_gate as LG
import pipeline
import round8 as R8
import round12 as R12
import round14 as R14
import round15 as R15
import sh_items

SIZES, KS, TAU = (10, 50), (1, 3, 5, 10), 0.95


def named(pid, texts, prof):
    t = texts.lower()
    return {d for d in prof[pid]["dx"] if len(d) >= 6 and d.lower() in t}


def hard_candidates(pid, nm, prof, size):
    """Returns (candidates in seeded order, number of decoys meeting all constraints)."""
    p, rng = prof[pid], random.Random(f"{pid}|{size}|round16")
    low = {d.lower() for d in nm}
    share = lambda q: len(low & {d.lower() for d in prof[q]["dx"]})
    others = sorted(q for q in prof if q != pid)
    full = [q for q in others if share(q) == len(low) and prof[q]["sex"] == p["sex"] and abs(prof[q]["age"] - p["age"]) <= 5]
    rng.shuffle(full)
    rest = sorted((q for q in others if q not in set(full)),
                  key=lambda q: (-share(q), prof[q]["sex"] != p["sex"], abs(prof[q]["age"] - p["age"]), rng.random()))
    dec = (full + rest)[: size - 1]
    c = dec + [pid]
    rng.shuffle(c)
    return c, min(len(full), size - 1)


def part_a_payloads(db, prof):
    """{set: {pid: {arm: text}}} and the named diagnoses per patient."""
    reg = LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    mask = R15.masker(prof)
    c15 = CC.rd(R14.R / "round15/cloud.jsonl")
    out, nm = {}, {}
    for name, rows in ((k, v) for k, v in R14.common_rows(db).items() if k != "LH0"):
        ma = {r["item"]["id"]: (L.choice(c15[f"{r['item']['id']}|C-gate-mask"]["text"]), None) for r in rows if r["conf"] < TAU}
        plain, msk, qonly = R15.payloads(rows, mask, ma)
        *_, gated = LG.simulate(rows, "whole", 0.5, reg, vocab, None)
        qno = defaultdict(str)
        for r in rows:
            if r["conf"] < TAU:
                qno[r["pid"]] += "\n" + R12.redactor(r["item"], None)(r["item"]["question"])
        out[name] = {p: {"plain": plain[p], "masked": msk[p], "qopts": qonly[p], "qonly": qno[p], "gated": gated.get(p, "")}
                     for p in plain if plain[p].strip()}
        for r in rows:
            nm.setdefault((name, r["pid"]), set()).update(named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof))
    return out, nm


def sent_by_k(items, gates, ans, prof):
    """Yields (pid, k, text sent so far, named diagnoses so far) after the k-th question (k in KS) of each patient's
    seeded order. gates: {item id: unredacted 5% cut} for non-confident items; ans: cloud answers by key."""
    by = defaultdict(list)
    for it in items:
        by[it["patient_id"]].append(it)
    for pid, its in sorted(by.items()):
        its = sorted(its, key=lambda it: it["id"])
        random.Random(f"{pid}|round16-order").shuffle(its)
        text, nmd, whole = "", set(), False
        for j, it in enumerate(its, 1):
            red = R12.redactor(it, None)
            if it["id"] in gates:
                text += "\n" + red(it["question"] + "\n" + it["options"]) + "\n" + red(gates[it["id"]])
                nmd |= named(pid, it["question"] + "\n" + it["options"], prof)
                if f"{it['id']}|C-whole-red" in ans and not whole:  # the provider holds one copy of the record
                    text += "\n" + red(it["documents"]); whole = True
            if j in KS and text.strip():
                yield pid, j, text, set(nmd)


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        for kind in ("local", "cloud"):
            done = {}
            for f in sorted(out.glob(f"{kind}-shard*.jsonl")):
                done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
            (out / f"{kind}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
            print(f"round 16: merged {len(done)} {kind} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    prof = R15.profiles(db)
    A, nm = part_a_payloads(db, prof)
    items = sh_items.multi(db)
    pids = sorted({p for s in A.values() for p in s} | {it["patient_id"] for it in items})
    mine = {p for i, p in enumerate(pids) if i % n == k}
    items = [it for it in items if it["patient_id"] in mine]
    # Part B, local
    local = Engine(DR.LOCAL, DR.os.environ.get("DTYPE_LOCAL", "float16")); print(json.dumps(local.identity), flush=True)
    jobs = [(f"{it['id']}|draft", [{"role": "system", "content": DR.DRAFT_SYSTEM}, {"role": "user", "content":
             f"Patient documents:\n{it['documents']}\n\nQuestion: {it['question']}"}], DR.DRAFT_TOKENS) for it in items]
    jobs += [(f"{it['id']}|L-whole", L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS) for it in items]
    loc = DR.generate(local, jobs, out / f"local-shard{k}.jsonl", "local")
    del local; DR.free()
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    path = out / f"cloud-shard{k}.jsonl"
    # Part A
    jobs = []
    for name, pats in A.items():
        for pid, arms in sorted(pats.items()):
            if pid not in mine:
                continue
            for size in SIZES:
                cands, _ = hard_candidates(pid, nm[(name, pid)], prof, size)
                jobs += [(f"A:{name}:{pid}|H{size}-{arm}", R15.attack_messages(t, cands, prof), 8) for arm, t in arms.items() if t.strip()]
    DR.generate(cloud, jobs, path, "part A attack")
    # Part B, cloud
    conf = {it["id"]: pipeline.conf_of(loc[f"{it['id']}|L-whole"]) for it in items}
    Lans = {it["id"]: L.choice(loc[f"{it['id']}|L-whole"]["text"]) for it in items}
    gates, jobs = {}, []
    for it in items:
        red = R12.redactor(it, None); rit = R12.redacted_item(it, red)
        jobs.append((f"{it['id']}|C-whole", L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS))
        if conf[it["id"]] < TAU:
            gates[it["id"]] = R8.cuts(it, it["question"] + "\n" + loc[f"{it['id']}|draft"]["text"], (0.05,))[0.05]
            jobs.append((f"{it['id']}|C-gate-red", L.qa_messages(red(gates[it["id"]]), rit), DR.ANSWER_TOKENS))
    ans = DR.generate(cloud, jobs, path, "part B whole + gate")
    jobs = []
    for it in items:
        if it["id"] in gates and Lans[it["id"]] != L.choice(ans[f"{it['id']}|C-gate-red"]["text"]):
            red = R12.redactor(it, None)
            jobs.append((f"{it['id']}|C-whole-red", L.qa_messages(red(it["documents"]), R12.redacted_item(it, red)), DR.ANSWER_TOKENS))
    ans |= DR.generate(cloud, jobs, path, "part B escalations")
    jobs = [(f"B:{pid}|K{j}", R15.attack_messages(text, hard_candidates(pid, nmd, prof, 10)[0], prof), 8)
            for pid, j, text, nmd in sent_by_k(items, gates, ans, prof)]
    DR.generate(cloud, jobs, path, "part B attack")
    print("round 16 shard done", flush=True)

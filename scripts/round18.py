"""Round 18 (fourth review E1, E2; docs/prereg_draft_retrieval.md, "Round 18").

E1, does the attacker read the text? On the round-16 (dx) and round-17 (sa) candidate sets of ten, the 9B gets an
empty payload, or the plain payload of another patient of the same set (the next patient id, cyclically). Keys
`{set}:{pid}|E1-{rule}-{empty,other}`. A no-text CPU attacker is in round18_eval.py.
E2, a weaker registry for the 9B. The decoys are chosen with the full registry (round-17 sa rule), but the entries
the 9B sees list (half) each diagnosis kept with probability 0.5 (seeded per patient), home medications kept, or
(cat) diagnosis categories only, no medications. Payloads: plain and strong-masked (round 17). Keys
`{set}:{pid}|E2-{half,cat}-{plain,strongmask}`. SHARD="k/n" handles patients with index % n == k; a pass without
SHARD merges.
"""
import json, random, sqlite3

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import cascade_conf as CC
import lh_common as L
import round14 as R14
import round15 as R15
import round16 as R16
import round17 as R17

EMPTY = "(Nothing was sent about this patient.)"


def weak_profiles(db, prof):
    cat = {n.lower(): c for n, c in sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("select display_name, category from diagnoses")}
    half = {p: {**x, "dx": [d for d in x["dx"] if random.Random(f"{p}|{d}|half").random() < 0.5]} for p, x in prof.items()}
    cats = {p: {**x, "dx": sorted({cat.get(d.lower(), "other") for d in x["dx"]}), "meds": []} for p, x in prof.items()}
    return {"half": half, "cat": cats}


def setup(db):
    prof = R15.profiles(db)
    c17 = CC.rd(R14.R / "round17/cloud.jsonl")
    gate = {k.split("|")[0]: L.choice(v["text"]) for k, v in c17.items() if k.endswith("|C-gate-smask")}
    A = R17.payloads(db, prof, gate)
    sets = {s: rows for s, rows in R14.common_rows(db).items() if s != "LH0"}
    nm = {}
    for name, rows in sets.items():
        for r in rows:
            nm.setdefault((name, r["pid"]), set()).update(R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof))
    return prof, A, nm


def other_of(pats):
    ps = sorted(pats)
    return {p: ps[(i + 1) % len(ps)] for i, p in enumerate(ps)}


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        done = {}
        for f in sorted(out.glob("cloud-shard*.jsonl")):
            done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
        (out / "cloud.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
        print(f"round 18: merged {len(done)} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    prof, A, nm = setup(db)
    weak = weak_profiles(db, prof)
    pids = sorted({p for pats in A.values() for p in pats})
    mine = {p for i, p in enumerate(pids) if i % n == k}
    jobs = []
    for name, pats in A.items():
        oth = other_of(pats)
        for pid in sorted(pats):
            if pid not in mine:
                continue
            c = {"dx": R16.hard_candidates(pid, nm[(name, pid)], prof, 10)[0], "sa": R17.sa_candidates(pid, nm[(name, pid)], prof, 10)}
            for rule, cands in c.items():
                jobs += [(f"{name}:{pid}|E1-{rule}-empty", R15.attack_messages(EMPTY, cands, prof), 8),
                         (f"{name}:{pid}|E1-{rule}-other", R15.attack_messages(pats[oth[pid]]["plain"], cands, prof), 8)]
            for reg, wp in weak.items():
                jobs += [(f"{name}:{pid}|E2-{reg}-{arm}", R15.attack_messages(pats[pid][arm], c["sa"], wp), 8)
                         for arm in ("plain", "strongmask") if pats[pid][arm].strip()]
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    DR.generate(cloud, jobs, out / f"cloud-shard{k}.jsonl", "attack")
    print("round 18 shard done", flush=True)

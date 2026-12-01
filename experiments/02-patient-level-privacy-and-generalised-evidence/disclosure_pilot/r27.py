"""Round 27 (GPU): second attacker family. MediPhi-Instruct (Phi-3.5) attacks the exact payloads of rounds 21-25
(ten same-sex/age candidates, round-17 prompt), next to the 9B and the string attackers of round 26.
Original round-26 notes: is the LLM attacker's length effect an artefact? Re-score the exact payloads of rounds 21-25 with
two no-model string attackers that cannot be diluted by extra text (Kansal et al. linkage.py and round16_eval.baseline):
  in-set  : overlap of registry diagnosis names, among the same ten candidates the 9B saw (chance 10%)
  registry: overlap ranking over all 1,268 registry patients (chance 0.08%)
If string linkage rises (or stays) with payload length while 9B linkage falls, the 9B's drop is dilution, not privacy."""
import glob, json, os, random, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "vk/ported/ishaan_7077e6e"), str(HERE.parent / "vk/scripts")]
import linkage as LK, round12 as R12, round14 as R14, round15 as R15, round16 as R16, round16_eval as E16, round17 as R17  # noqa: E402
from round21 import generaliser  # noqa: E402
from context_view import local_context  # noqa: E402
from ga_eval import sh_cases  # noqa: E402
from generic_lookup import lookup, units  # noqa: E402
from lookup_only import pooled, clustered  # noqa: E402

GA = Path.home() / "tah/engine/runs/a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"


ALL = []


def score(views, cands, prof, reg, vocab, name):
    ALL.append((name, views, cands))


def score_strings(views, cands, prof, reg, vocab, name):
    pids = sorted(cands)
    rows = [{"patient_id": p} for p in pids]
    res = {}
    for a, v in views.items():
        ins = np.array([E16.baseline(v[p], cands[p], p, prof, vocab) for p in pids])
        full = np.array([LK.attack(v[p], p, reg, vocab)[0] for p in pids])
        res[a] = (ins, full, float(np.mean([len(v[p]) for p in pids])))
    base = next(iter(views))
    for a, (ins, full, chars) in res.items():
        out = {"set": name, "payload": a, "chars": chars, "string_inset_top1": float(ins.mean()),
               "string_registry_top1": float(full.mean())}
        for ref in ("whole", "fallback", "questions", "qopts"):
            if ref in res and ref != a:
                g, ci = clustered(rows, ins, res[ref][0]); out[f"inset_vs_{ref}"] = [g, *ci]
        print(json.dumps(out), flush=True)


def main():
    db, = glob.glob(os.path.expanduser("~/tah/datasets/synthetic-hospital/*/benchmark_v1.3.db"))
    prof, reg = R15.profiles(db), LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    gen = generaliser(db, prof)

    # rounds 21-23 payloads (strong gateway), rebuilt exactly as round21.py builds them
    for name, rows in R14.common_rows(db).items():
        if name == "LH0":
            continue
        pay, nm = {a: {} for a in ("qopts", "whole", "lookonly", "randonly", "lookgen")}, {}
        for r in rows:
            nm.setdefault(r["pid"], set()).update(R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof))
            if r["conf"] >= R14.TAU:
                continue
            it = r["item"]; red = R12.redactor(it, r["patient"]); rit = R12.redacted_item(it, red)
            ev = lookup(red(it["documents"]), rit["question"], "", 800)
            rng, pool, rnd = random.Random(f"{it['id']}|r22"), [f"[{t}] {u[:240]}" for t, u in units(red(it["documents"]))], []
            rng.shuffle(pool)
            for line in pool:
                if sum(len(x) + 1 for x in rnd) + len(line) + 1 > len(ev):
                    continue
                rnd.append(line)
            q = red(it["question"] + "\n" + it["options"])
            add = lambda a, t: pay[a].__setitem__(r["pid"], pay[a].get(r["pid"], "") + "\n" + t)
            add("qopts", q)
            add("whole", q + "\n" + red(r["gate"]) + ("\n" + red(it["documents"]) if R14.escalated(r) else ""))
            add("lookonly", q + "\n" + ev)
            add("randonly", q + "\n" + "\n".join(rnd))
            add("lookgen", q + "\n" + gen(ev, it["question"] + "\n" + it["options"]))
        cands = {p: R17.sa_candidates(p, nm[p], prof, 10) for p in pay["qopts"]}
        score({a: {p: v[p] for p in cands} for a, v in pay.items()}, cands, prof, reg, vocab, name)

    # round-25 payloads (weak-reader gateway)
    ga = [json.loads(l) for l in GA.read_text().splitlines()][:817]
    sh = sh_cases()
    for c, g in zip(sh, ga):
        assert (c["patient_id"], c["gold"]) == (g["patient_id"], g["gold"])
        c["dis"] = g["dis"]
        for b in (800, 1600):
            c[f"ev_{b}"] = lookup(c["documents"], c["question"], "", b)
            c[f"evg_{b}"] = gen(c[f"ev_{b}"], c["question"] + "\n" + c["options"])
    send = {"questions": lambda c: [f"Question: {c['question']}\n{c['options']}"],
            "fallback": lambda c: [local_context(c, 2400)] + ([local_context(c)] if c["dis"] else []),
            **{f"{k}_{b}": (lambda k, b: lambda c: [f"Question: {c['question']}\n{c['options']}",
                                                    c[f"{'evg' if k == 'lookgen' else 'ev'}_{b}"]])(k, b)
               for k in ("look", "lookgen") for b in (800, 1600)}}
    views, nm = {}, {}
    for c in sh:
        nm.setdefault(c["patient_id"], set()).update(R16.named(c["patient_id"], c["question"] + "\n" + c["options"], prof))
    for a, f in send.items():
        per = {}
        for c in sh:
            per.setdefault(c["patient_id"], []).extend(f(c))
        views[a] = {p: pooled(t) for p, t in per.items()}
    cands = {p: R17.sa_candidates(p, nm[p], prof, 10) for p in sorted(nm)}
    score(views, cands, prof, reg, vocab, "weak-reader SH")

    import draft_retrieval as DR
    eng = DR.HF(os.environ["ATTACKER_MODEL"], "float16")
    print(json.dumps(eng.identity), flush=True)
    jobs = [(f"{name}|{a}|{p}", R15.attack_messages(v[p], cands[p], prof), 8)
            for name, views, cands in ALL for a, v in views.items() for p in cands]
    att = DR.generate(eng, jobs, Path("r27-attack.jsonl"), "mediphi")
    for name, views, cands in ALL:
        pids = sorted(cands)
        rows = [{"patient_id": p} for p in pids]
        hit = {a: np.array([E16.hit(att.get(f"{name}|{a}|{p}"), cands[p], p) for p in pids]) for a in views}
        parsed = {a: float(np.mean([bool(__import__("re").search(r"\b([1-9][0-9]?)\b", (att.get(f"{name}|{a}|{p}") or {}).get("text", ""))) for p in pids])) for a in views}
        for a, h in hit.items():
            out = {"set": name, "payload": a, "attacker": "MediPhi-Instruct", "top1": float(h.mean()), "answer_parsed": parsed[a],
                   "chars": float(np.mean([len(views[a][p]) for p in pids]))}
            for ref in ("whole", "fallback", "questions", "qopts", "lookonly", "look_1600"):
                if ref in hit and ref != a:
                    g, ci = clustered(rows, h, hit[ref]); out[f"vs_{ref}"] = [g, *ci]
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

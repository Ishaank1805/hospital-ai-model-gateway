"""Round 25: does short + generalised evidence solve the weak-reader gateway?
Weak-reader pipeline (2B on a 6,500-char view; SH 817 held-out + LongHealth 400). Policies:
  fallback   compact 2,400-char excerpt every question, 6,500-char excerpt on 2B/9B disagreement (current design)
  look_B     lookup-only, budget B in {800, 1600} (answers from run 6c304ce2)
  lookgen_B  lookup-only with the round-23 generaliser applied on-site (new answers)
Utility on both datasets; on Synthetic Hospital (294 patients) two attacks on everything a policy sent per patient:
registry re-identification (round-17 9B attacker, ten same-sex/age decoys) and collateral inference (2,039 profile probes)."""
import gc, glob, json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "vk/ported/ishaan_7077e6e"), str(HERE.parent / "vk/scripts")]
import draft_retrieval as DR  # noqa: E402
import round15 as R15, round16 as R16, round16_eval as E16, round17 as R17  # noqa: E402
from round21 import generaliser  # noqa: E402
from consult import Reader  # noqa: E402
from context_view import local_context  # noqa: E402
from ga_eval import sh_cases, lh_cases, CLOUD  # noqa: E402
from generic_lookup import lookup  # noqa: E402
from lookup_only import pooled, clustered  # noqa: E402

RUNS = Path.home() / "tah/engine/runs"
GA = RUNS / "a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"
SWEEP = RUNS / "6c304ce2-ad42-4957-b559-6bba48578390/repo/disclosure_pilot/budget-sweep.jsonl"
PROBES = RUNS / "8f5c4bb9-5a1a-4440-8bba-c682b8d81fa7/repo/disclosure_pilot/priv-attack.jsonl"
BUDGETS = (800, 1600)


def main():
    db, = glob.glob(os.path.expanduser("~/tah/datasets/synthetic-hospital/*/benchmark_v1.3.db"))
    prof = R15.profiles(db)
    gen = generaliser(db, prof)
    ga = [json.loads(l) for l in GA.read_text().splitlines()]
    sw = [json.loads(l) for l in SWEEP.read_text().splitlines()]
    cases = sh_cases() + lh_cases()
    for c, g, w in zip(cases, ga, sw):
        assert (c["dataset"], c["patient_id"], c["gold"]) == (g["dataset"], g["patient_id"], g["gold"]) == (w["dataset"], w["patient_id"], w["gold"])
        c.update(fallback=g["fallback"], dis=g["dis"], **{f"look_{b}": w[f"lo_{b}"] for b in BUDGETS})
        keep = c["question"] + "\n" + c["options"]
        for b in BUDGETS:
            c[f"ev_{b}"] = lookup(c["documents"], c["question"], "", b)
            c[f"evg_{b}"] = gen(c[f"ev_{b}"], keep)
    r = Reader("cloud")
    for i, c in enumerate(cases):
        for b in BUDGETS:
            c[f"lookgen_{b}"] = r.answer(f"Question: {c['question']}\n{c['options']}\nOn-site evidence lines:\n{c[f'evg_{b}']}" + CLOUD)
        if (i + 1) % 200 == 0:
            print(f"progress utility {i + 1}/{len(cases)}", flush=True)
    arms = ["fallback", *[f"{k}_{b}" for k in ("look", "lookgen") for b in BUDGETS]]
    for ds in ("SH", "LH"):
        rows = [c for c in cases if c["dataset"] == ds]
        ref = np.array([c["fallback"] == c["gold"] for c in rows], int)
        for a in arms:
            h = np.array([c[a] == c["gold"] for c in rows], int)
            g_, ci = clustered(rows, h, ref)
            print(json.dumps({"kind": "utility", "dataset": ds, "arm": a, "accuracy": float(h.mean()),
                              "vs_fallback": g_, "vs_fallback_ci": ci}), flush=True)

    sh = [c for c in cases if c["dataset"] == "SH"]
    send = {"questions": lambda c: [f"Question: {c['question']}\n{c['options']}"],
            "fallback": lambda c: [local_context(c, 2400)] + ([local_context(c)] if c["dis"] else []),
            **{f"{k}_{b}": (lambda k, b: lambda c: [f"Question: {c['question']}\n{c['options']}",
                                                    c[f"{'evg' if k == 'lookgen' else 'ev'}_{b}"]])(k, b)
               for k in ("look", "lookgen") for b in BUDGETS}}
    views = {a: {} for a in send}
    for a, f in send.items():
        per = {}
        for c in sh:
            per.setdefault(c["patient_id"], []).extend(f(c))
        views[a] = {p: pooled(t) for p, t in per.items()}
    probes = [json.loads(l) for l in PROBES.read_text().splitlines()]
    coll = {}
    for a in ("lookgen_800", "lookgen_1600"):
        coll[a] = np.array([r.answer(f"Text received about one patient:\n{views[a][q['pid']]}\n\n{q['q']}\n{q['options']}\n"
                                     "Answer with one option letter.") == q["gold"] for q in probes], int)
        print(f"progress collateral {a}", flush=True)
    prow = [{"patient_id": q["pid"]} for q in probes]
    fb = np.array([q["fallback"] for q in probes], int)
    for a, h in coll.items():
        g_, ci = clustered(prow, h, fb)
        print(json.dumps({"kind": "collateral", "policy": a, "attack_accuracy": float(h.mean()), "vs_fallback": g_,
                          "vs_fallback_ci": ci}), flush=True)
    del r; gc.collect(); torch.cuda.empty_cache()

    eng = DR.HF(os.environ["CLOUD_MODEL"], "float16")
    nm, jobs, cands = {}, [], {}
    for c in sh:
        nm.setdefault(c["patient_id"], set()).update(R16.named(c["patient_id"], c["question"] + "\n" + c["options"], prof))
    for pid in sorted(nm):
        cands[pid] = R17.sa_candidates(pid, nm[pid], prof, 10)
        jobs += [(f"{pid}|{a}", R15.attack_messages(views[a][pid], cands[pid], prof), 8) for a in send]
    att = DR.generate(eng, jobs, Path("r25-attack.jsonl"), "attack")
    hits = {a: np.array([E16.hit(att.get(f"{p}|{a}"), cands[p], p) for p in sorted(nm)], float) for a in send}
    rows = [{"patient_id": p} for p in sorted(nm)]
    for a, h in hits.items():
        out = {"kind": "identity", "policy": a, "patients": len(rows), "top1": float(h.mean()),
               "chars_per_patient": float(np.mean([len(views[a][p]) for p in sorted(nm)]))}
        for ref in ("fallback", "questions"):
            g_, ci = clustered(rows, h, hits[ref])
            out[f"vs_{ref}"], out[f"vs_{ref}_ci"] = g_, ci
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

"""Privacy-utility frontier for lookup-only cloud requests on both datasets.
Budgets B in {200, 400, 800, 1600}. For each policy:
  utility  : system accuracy (lookup-only: the 9B answer from question+options+lookup(B)); reference policies reuse
             earlier runs (compact-only, fallback).
  leak-LOO : dataset-agnostic leave-one-question-out attack. For each question q of patient p, the 9B attacker sees
             everything the policy sent about p for p's OTHER questions (deduplicated, capped) and answers q.
             Attack accuracy above the questions-only floor is information about p that the policy leaked.
  leak-SH  : the 2039 profile probes (conditions, age band) of run 8f5c4bb9, for lookup budgets 200 and 1600
             (400 and 800 were measured in run 0fe4c89d)."""
import json
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from ga_eval import sh_cases, lh_cases, CLOUD
from generic_lookup import lookup
from lookup_only import pooled, clustered

RUNS = Path.home() / "tah/engine/runs"
GA = RUNS / "a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"
PROBES = RUNS / "8f5c4bb9-5a1a-4440-8bba-c682b8d81fa7/repo/disclosure_pilot/priv-attack.jsonl"
BUDGETS = (200, 400, 800, 1600)


def main():
    ga = [json.loads(l) for l in GA.read_text().splitlines()]
    cases = sh_cases() + lh_cases()
    for c, g in zip(cases, ga):
        assert (c["dataset"], c["patient_id"], c["gold"]) == (g["dataset"], g["patient_id"], g["gold"])
        c.update(local=g["local"], cloud_initial=g["cloud_initial"], fallback=g["fallback"], dis=g["dis"])
        for b in BUDGETS:
            c[f"ev_{b}"] = lookup(c["documents"], c["question"], "", b)
    r = Reader("cloud")
    for i, c in enumerate(cases):
        for b in BUDGETS:
            c[f"lo_{b}"] = r.answer(f"Question: {c['question']}\n{c['options']}\nOn-site evidence lines:\n{c[f'ev_{b}']}" + CLOUD)
        if (i + 1) % 200 == 0:
            print(f"progress utility {i + 1}/{len(cases)}", flush=True)

    for ds in ("SH", "LH"):
        rows = [c for c in cases if c["dataset"] == ds]
        ref = np.array([c["fallback"] == c["gold"] for c in rows], int)
        for arm in ("local", "cloud_initial", "fallback", *[f"lo_{b}" for b in BUDGETS]):
            h = np.array([c[arm] == c["gold"] for c in rows], int)
            g, ci = clustered(rows, h, ref)
            print(json.dumps({"kind": "utility", "dataset": ds, "arm": arm, "accuracy": float(h.mean()),
                              "vs_fallback": g, "vs_fallback_ci": ci}), flush=True)
    Path("budget-sweep.jsonl").write_text("".join(json.dumps({k: c[k] for k in ("dataset", "patient_id", "gold", *[f"lo_{b}" for b in BUDGETS])}) + "\n" for c in cases))

    sent = {"questions_only": lambda c: [f"Question: {c['question']}"],
            "compact": lambda c: [local_context(c, 2400)],
            "fallback": lambda c: [local_context(c, 2400)] + ([local_context(c)] if c["dis"] else []),
            **{f"lookup_only_{b}": (lambda b: lambda c: [f"Question: {c['question']}", c[f"ev_{b}"]])(b) for b in BUDGETS}}
    by_p = {}
    for i, c in enumerate(cases):
        by_p.setdefault((c["dataset"], c["patient_id"]), []).append(i)
    loo = {}
    for name, f in sent.items():
        hits = []
        for i, c in enumerate(cases):
            others = [t for j in by_p[(c["dataset"], c["patient_id"])] if j != i for t in f(cases[j])]
            view = pooled(others)[:6000]  # keeps the attack prompt under the 3000-token reader cap on LongHealth
            hits.append(r.answer(f"Text received earlier about this patient:\n{view}\n\nQuestion: {c['question']}\n"
                                 f"{c['options']}\nAnswer with one option letter.") == c["gold"])
        loo[name] = (np.array(hits, int), float(np.mean([len(pooled([t for j in by_p[k] for t in f(cases[j])]))
                                                         for k in by_p if k[0] == "SH"])))
        print(f"progress loo {name}", flush=True)

    for ds in ("SH", "LH"):
        idx = [i for i, c in enumerate(cases) if c["dataset"] == ds]
        rows = [cases[i] for i in idx]
        lref = loo["fallback"][0][idx]
        for name, (h, chars) in loo.items():
            g, ci = clustered(rows, h[idx], lref)
            print(json.dumps({"kind": "leak_loo", "dataset": ds, "policy": name, "attack_accuracy": float(h[idx].mean()),
                              "vs_fallback": g, "vs_fallback_ci": ci,
                              "sh_mean_chars_per_patient": chars if ds == "SH" else None}), flush=True)

    probes = [json.loads(l) for l in PROBES.read_text().splitlines()]
    prow = [{"patient_id": q["pid"]} for q in probes]
    fb = np.array([q["fallback"] for q in probes], int)
    for b in (200, 1600):
        per = {}
        for c in cases:
            if c["dataset"] == "SH":
                per.setdefault(c["patient_id"], []).extend([f"Question: {c['question']}", c[f"ev_{b}"]])
        views = {p: pooled(t) for p, t in per.items()}
        h = np.array([r.answer(f"Text received about one patient:\n{views[q['pid']]}\n\n{q['q']}\n{q['options']}\n"
                               "Answer with one option letter.") == q["gold"] for q in probes], int)
        g, ci = clustered(prow, h, fb)
        print(json.dumps({"kind": "leak_profile", "policy": f"lookup_only_{b}", "attack_accuracy": float(h.mean()),
                          "vs_fallback": g, "vs_fallback_ci": ci,
                          "mean_chars_per_patient": float(np.mean([len(v) for v in views.values()]))}), flush=True)
    Path("budget-sweep.jsonl").write_text("".join(json.dumps({k: c[k] for k in ("dataset", "patient_id", "gold", *[f"lo_{b}" for b in BUDGETS])}) + "\n" for c in cases))


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

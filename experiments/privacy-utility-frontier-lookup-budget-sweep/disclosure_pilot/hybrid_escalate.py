"""Hybrid: lookup-only first (question + options + 800 lookup chars). Only when the 2B and that 9B answer
disagree, escalate to compact view (2400) + the same lookup lines. Utility on SH 817 + LH 400; attack on SH with
the same 2039 probes over what this policy pools per patient."""
import json
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from ga_eval import sh_cases, lh_cases, CLOUD
from lookup_only import pooled, clustered

RUNS = Path.home() / "tah/engine/runs"
GA = RUNS / "a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"
LO = RUNS / "0fe4c89d-ebb6-4179-88ab-0e74b93a299f/repo/disclosure_pilot/lookup-only.jsonl"
PROBES = RUNS / "8f5c4bb9-5a1a-4440-8bba-c682b8d81fa7/repo/disclosure_pilot/priv-attack.jsonl"


def main():
    ga = [json.loads(l) for l in GA.read_text().splitlines()]
    lo = [json.loads(l) for l in LO.read_text().splitlines()]
    cases = sh_cases() + lh_cases()
    for c, g, o in zip(cases, ga, lo):
        assert (c["dataset"], c["patient_id"], c["gold"]) == (g["dataset"], g["patient_id"], g["gold"]) == \
               (o["dataset"], o["patient_id"], o["gold"])
        c.update(local=g["local"], fallback=g["fallback"], ev=g["ev_800"], lo=o["lo_800"])
        c["esc"] = c["local"] != c["lo"]
    r = Reader("cloud")
    todo = [c for c in cases if c["esc"]]
    for i, c in enumerate(todo):
        c["hyb_answer"] = r.answer(local_context(c, 2400) + f"\nOn-site evidence lines:\n{c['ev']}" + CLOUD)
        if (i + 1) % 100 == 0:
            print(f"progress escalate {i + 1}/{len(todo)}", flush=True)
    for c in cases:
        c["hybrid"] = c["hyb_answer"] if c["esc"] else c["lo"]
    for ds in ("SH", "LH"):
        rows = [c for c in cases if c["dataset"] == ds]
        ref = np.array([c["fallback"] == c["gold"] for c in rows], int)
        for arm in ("fallback", "lo", "hybrid"):
            h = np.array([c[arm] == c["gold"] for c in rows], int)
            g, ci = clustered(rows, h, ref)
            print(json.dumps({"dataset": ds, "arm": arm, "n": len(rows), "accuracy": float(h.mean()),
                              "escalated_share": float(np.mean([c["esc"] for c in rows])),
                              "vs_fallback": g, "vs_fallback_ci": ci}), flush=True)

    probes = [json.loads(l) for l in PROBES.read_text().splitlines()]
    per = {}
    for c in cases:
        if c["dataset"] != "SH":
            continue
        per.setdefault(c["patient_id"], []).extend(
            [f"Question: {c['question']}", c["ev"]] + ([local_context(c, 2400)] if c["esc"] else []))
    views = {p: pooled(t) for p, t in per.items()}
    hit = np.array([r.answer(f"Text received about one patient:\n{views[q['pid']]}\n\n{q['q']}\n{q['options']}\n"
                             "Answer with one option letter.") == q["gold"] for q in probes], int)
    g, ci = clustered([{"patient_id": q["pid"]} for q in probes], hit, np.array([q["fallback"] for q in probes], int))
    print(json.dumps({"attack_policy": "hybrid", "attack_accuracy": float(hit.mean()), "vs_fallback": g,
                      "vs_fallback_ci": ci, "mean_chars_per_patient": float(np.mean([len(v) for v in views.values()]))}),
          flush=True)
    Path("hybrid.jsonl").write_text("".join(json.dumps({k: c.get(k) for k in ("dataset", "patient_id", "gold", "local",
                                    "lo", "esc", "hybrid", "fallback")}) + "\n" for c in cases))


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

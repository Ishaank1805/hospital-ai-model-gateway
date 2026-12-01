"""Lookup-only cloud requests: the cloud never receives a chart excerpt. Every cloud request is question + options
+ generic on-site lookup lines (budget 400 or 800 chars). Utility on SH (817 held-out) and LH (400), and the
longitudinal attack (same 2039 SH probes as run 8f5c4bb9) on what each lookup-only policy discloses.
Routing as before: the 2B answers locally; if the 9B's lookup-only answer disagrees, the system takes the 9B answer."""
import json
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from ga_eval import sh_cases, lh_cases, CLOUD

RUNS = Path.home() / "tah/engine/runs"
GA = RUNS / "a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"
PROBES = RUNS / "8f5c4bb9-5a1a-4440-8bba-c682b8d81fa7/repo/disclosure_pilot/priv-attack.jsonl"
CAP = 7500


def pooled(texts):
    seen, out = set(), []
    for t in texts:
        for line in t.splitlines():
            line = line.strip()
            if line and line not in seen:
                seen.add(line); out.append(line)
    return "\n".join(out)[:CAP]


def clustered(rows, h, ref):
    pids = sorted({r["patient_id"] for r in rows})
    by_p = {p: np.array([i for i, r in enumerate(rows) if r["patient_id"] == p]) for p in pids}
    rng = np.random.default_rng(20261123)
    boots = [np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
    d = h - ref
    return float(d.mean()), np.quantile([d[b].mean() for b in boots], [.025, .975]).tolist()


def main():
    ga = [json.loads(l) for l in GA.read_text().splitlines()]
    cases = sh_cases() + lh_cases()
    for c, g in zip(cases, ga):
        assert (c["dataset"], c["patient_id"], c["gold"]) == (g["dataset"], g["patient_id"], g["gold"])
        c.update({k: g[k] for k in ("local", "cloud_initial", "wide", "fallback", "ev_400", "ev_800")})
    r = Reader("cloud")
    for i, c in enumerate(cases):
        for b in (400, 800):
            c[f"lo_{b}"] = r.answer(f"Question: {c['question']}\n{c['options']}\nOn-site evidence lines:\n{c[f'ev_{b}']}" + CLOUD)
            c[f"sys_{b}"] = c[f"lo_{b}"]  # agree -> same answer; disagree -> trust the cloud reading, no further disclosure
        if (i + 1) % 200 == 0:
            print(f"progress utility {i + 1}/{len(cases)}", flush=True)
    for ds in ("SH", "LH"):
        rows = [c for c in cases if c["dataset"] == ds]
        ref = np.array([c["fallback"] == c["gold"] for c in rows], int)
        for arm in ("local", "cloud_initial", "fallback", "lo_400", "lo_800"):
            h = np.array([c[arm] == c["gold"] for c in rows], int)
            g, ci = clustered(rows, h, ref)
            print(json.dumps({"dataset": ds, "arm": arm, "n": len(rows), "accuracy": float(h.mean()),
                              "vs_fallback": g, "vs_fallback_ci": ci}), flush=True)

    probes = [json.loads(l) for l in PROBES.read_text().splitlines()]
    sh = [c for c in cases if c["dataset"] == "SH"]
    views = {b: {} for b in (400, 800)}
    for b in (400, 800):
        per = {}
        for c in sh:
            per.setdefault(c["patient_id"], []).extend([f"Question: {c['question']}", c[f"ev_{b}"]])
        views[b] = {p: pooled(t) for p, t in per.items()}
    res = {}
    for b in (400, 800):
        res[b] = [r.answer(f"Text received about one patient:\n{views[b][q['pid']]}\n\n"
                           f"{q.get('q', 'Which of the following conditions does this patient have?')}\n{q['options']}\n"
                           "Answer with one option letter.") == q["gold"] for q in probes]
        print(f"progress attack lookup-only {b}", flush=True)
    prow = [{"patient_id": q["pid"]} for q in probes]
    kinds = np.array([q.get("kind", "condition") for q in probes])
    for name, v in [("none", [q["none"] for q in probes]), ("compact", [q["compact"] for q in probes]),
                    ("fallback", [q["fallback"] for q in probes]), ("lookup_only_400", res[400]), ("lookup_only_800", res[800])]:
        h = np.array(v, int)
        g, ci = clustered(prow, h, np.array([q["fallback"] for q in probes], int))
        print(json.dumps({"attack_policy": name, "attack_accuracy": float(h.mean()), "chance": 0.2,
                          "by_kind": {t: float(h[kinds == t].mean()) for t in ("condition", "age")},
                          "vs_fallback": g, "vs_fallback_ci": ci,
                          "mean_chars_per_patient": None if not name.startswith("lookup") else
                          float(np.mean([len(v) for v in views[int(name[-3:])].values()]))}), flush=True)
    Path("lookup-only.jsonl").write_text("".join(json.dumps({k: c[k] for k in ("dataset", "patient_id", "gold", "local",
                                                                                "cloud_initial", "fallback", "lo_400", "lo_800")}) + "\n" for c in cases))


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

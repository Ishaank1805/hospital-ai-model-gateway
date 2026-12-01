"""Longitudinal disclosure attack on Synthetic Hospital (294 held-out patients, 817 questions).
For each policy, pool everything the cloud received about a patient across all of that patient's questions
(deduplicated lines), then the 9B attacker answers 5-option questions about the patient's active diagnoses that
no question names (gold + 4 same-category diagnoses absent from the record, seeded). Attack accuracy above
chance (20%) is information the policy leaked.
Policies: compact (2400-char view per query, sent by all designs), fallback (+6500-char view on disagreements),
lookup_800 (+generic lookup lines), rerank_400 (+2B-reranked lines). Plus a no-disclosure floor."""
import glob
import json
import os
import random
import re
import sqlite3
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from ga_eval import sh_cases

RUNS = Path.home() / "tah/engine/runs"
GA = RUNS / "a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"
GUIDED = RUNS / "b127bf40-8997-4a25-a6dd-11c89b5b7fd0/repo/disclosure_pilot/ga-guided.jsonl"
CAP = 7500  # characters of pooled disclosure shown to the attacker (most recent-first truncation is avoided: lines are deduped, then cut)


def pooled(texts):
    seen, out = set(), []
    for t in texts:
        for line in t.splitlines():
            line = line.strip()
            if line and line not in seen:
                seen.add(line); out.append(line)
    text = "\n".join(out)
    return text[:CAP], len(text)


def main():
    cases = sh_cases()
    ga = [json.loads(l) for l in GA.read_text().splitlines()][:817]
    guided = {(g["patient_id"], g["gold"], g["ev_800"]): g for g in
              (json.loads(l) for l in GUIDED.read_text().splitlines()) if g["dataset"] == "SH"}
    sent = {p: {k: [] for k in ("none", "compact", "fallback", "lookup_800", "rerank_400")} for p in {c["patient_id"] for c in cases}}
    for c, g in zip(cases, ga):
        assert (c["patient_id"], c["gold"]) == (g["patient_id"], g["gold"])
        compact = local_context(c, 2400)
        s = sent[c["patient_id"]]
        s["compact"].append(compact)
        s["fallback"] += [compact] + ([local_context(c)] if g["dis"] else [])
        s["lookup_800"] += [compact] + ([g["ev_800"]] if g["dis"] else [])
        rr = guided.get((c["patient_id"], c["gold"], g["ev_800"])) if g["dis"] else None
        s["rerank_400"] += [compact] + ([rr["ev_rerank_400"]] if rr else [])
        s["none"].append(c["question"])  # questions alone (every design sends them)

    db, = glob.glob(os.path.expanduser("~/tah/datasets/synthetic-hospital/*/benchmark_v1.3.db"))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    name, cat, by_cat = {}, {}, {}
    for d, n, k in con.execute("select diagnosis_id, display_name, category from diagnoses"):
        name[d], cat[d] = n, k; by_cat.setdefault(k, []).append(d)
    rng = random.Random(20261123)
    probes = []
    by_name = {}
    for d, n in name.items():
        by_name.setdefault(n.lower(), d)
    for pid in sorted(sent):
        gt = json.loads(con.execute("select ground_truth from benchmark_ground_truth where task='patient_diagnosis' "
                                    "and patient_id=?", (int(pid),)).fetchone()[0])
        age, prim, comor = con.execute("select age, primary_diagnoses, comorbidities from longitudinal_patients "
                                       "where patient_id=?", (int(pid),)).fetchone()
        own = {a["display_name"].lower() for a in gt["active_diagnoses"]} | {x.lower() for x in json.loads(prim) + json.loads(comor)}
        chart = next(c["documents"] for c in cases if c["patient_id"] == pid).lower()
        asked = " ".join(sent[pid]["none"]).lower()
        for n in sorted({x for x in json.loads(prim) + json.loads(comor)}):
            d = by_name.get(n.lower())
            if d is None or n.lower() in asked:
                continue  # unmapped, or named by a question (disclosed equally by every design)
            pool = [x for x in by_cat.get(cat[d], []) if name[x].lower() not in own and name[x].lower() not in chart]
            if len(pool) < 4:
                continue
            opts = [name[d]] + [name[x] for x in rng.sample(sorted(pool), 4)]
            rng.shuffle(opts)
            probes.append({"pid": pid, "kind": "condition", "gold": "ABCDE"[opts.index(name[d])],
                           "q": "Which of the following conditions does this patient have?",
                           "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", opts))})
        dec = min(max(age // 10, 2), 8)  # decades shown: 5 consecutive, true one at a seeded position
        start = min(max(dec - rng.randrange(5), 1), 5)
        decs = list(range(start, start + 5))
        if dec in decs:
            probes.append({"pid": pid, "kind": "age", "gold": "ABCDE"[decs.index(dec)],
                           "q": "What is this patient's current age range?",
                           "options": "\n".join(f"{l}: {10 * x}-{10 * x + 9} years" for l, x in zip("ABCDE", decs))})
    print(json.dumps({"patients": len(sent), "probes": len(probes),
                      "pooled_chars_mean": {k: float(np.mean([pooled(sent[p][k])[1] for p in sent])) for k in sent[next(iter(sent))]},
                      "truncated_share": {k: float(np.mean([pooled(sent[p][k])[1] > CAP for p in sent])) for k in sent[next(iter(sent))]}}),
          flush=True)

    r = Reader("cloud")
    res = {}
    for k in ("none", "compact", "fallback", "lookup_800", "rerank_400"):
        views = {p: pooled(sent[p][k])[0] for p in sent}
        res[k] = [r.answer(f"Text received about one patient:\n{views[q['pid']]}\n\n{q['q']}\n{q['options']}\nAnswer with one option letter.") == q["gold"]
                  for q in probes]
        print(f"progress attack {k}", flush=True)
    pids = sorted({q["pid"] for q in probes})
    by_p = {p: np.array([i for i, q in enumerate(probes) if q["pid"] == p]) for p in pids}
    brng = np.random.default_rng(7)
    boots = [np.concatenate([by_p[p] for p in brng.choice(pids, len(pids))]) for _ in range(2000)]
    kinds = np.array([q["kind"] for q in probes])
    for k, v in res.items():
        h = np.array(v, int); d = h - np.array(res["fallback"], int)
        print(json.dumps({"policy": k, "attack_accuracy": float(h.mean()), "chance": 0.2,
                          "by_kind": {t: float(h[kinds == t].mean()) for t in ("condition", "age")},
                          "ci": np.quantile([h[b].mean() for b in boots], [.025, .975]).tolist(),
                          "vs_fallback": float(d.mean()),
                          "vs_fallback_ci": np.quantile([d[b].mean() for b in boots], [.025, .975]).tolist()}), flush=True)
    Path("priv-attack.jsonl").write_text("".join(json.dumps({**q, **{k: res[k][i] for k in res}}) + "\n"
                                                 for i, q in enumerate(probes)))


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

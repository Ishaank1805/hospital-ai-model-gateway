"""2B-guided on-site lookup on the disagreements of run a7f69dfe (SH 519 + LH 256).
  expand : the 2B proposes search terms (it sees the full question and options, all on-site); terms join the query.
  rerank : the 2B scores each candidate line (P(Yes) that it helps answer); best lines fill the budget.
The 9B then answers from its compact view + the chosen lines. Only the chosen lines leave the site."""
import gc
import json
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from generic_lookup import lookup, candidates
from ga_eval import sh_cases, lh_cases, CLOUD

PRIOR = Path.home() / "tah/engine/runs/a7f69dfe-324a-4c15-9163-d4cff2a70c04/repo/disclosure_pilot/ga-eval.jsonl"
BUDGETS = (400, 800)


def yes_prob(r, text):
    out = r.model(**r.inputs(text), logits_to_keep=1, use_cache=False)
    a, b = out.logits[0, -1, r.labels[:2]].float()
    return torch.sigmoid(a - b).item()


def main():
    prior = [json.loads(l) for l in PRIOR.read_text().splitlines()]
    cases = sh_cases() + lh_cases()
    assert len(prior) == len(cases) == 1217
    todo = []
    for c, p in zip(cases, prior):
        assert (c["dataset"], c["patient_id"], c["gold"]) == (p["dataset"], p["patient_id"], p["gold"])
        if p["dis"]:
            c.update(p); todo.append(c)
    print(json.dumps({"disagreements": len(todo)}), flush=True)

    edge = Reader("edge")
    for i, c in enumerate(todo):
        c["terms"] = edge.advice(f"{c['question']}\n{c['options']}\nList up to 8 short search terms (words or phrases "
                                 "likely written in the patient's notes) that would locate the evidence. "
                                 "Comma-separated, nothing else.")["text"][:300]
        cands = candidates(c["documents"], c["question"])
        scored = sorted(((yes_prob(edge, f"Question: {c['question']}\n{c['options']}\nNote line: {line}\n"
                                         "Does this line help answer the question?\nA: Yes\nB: No\nAnswer A or B."), j, line)
                         for j, (_, line) in enumerate(cands)), reverse=True)
        for b in BUDGETS:
            c[f"ev_expand_{b}"] = lookup(c["documents"], c["question"], "", b, extra=[c["terms"]])
            chosen, used = [], 0
            for s, j, line in scored:
                if used + len(line) + 1 <= b:
                    chosen.append((j, line)); used += len(line) + 1
            c[f"ev_rerank_{b}"] = "\n".join(l for _, l in sorted(chosen))
        if (i + 1) % 50 == 0:
            print(f"progress edge-guide {i + 1}/{len(todo)}", flush=True)
    del edge; gc.collect(); torch.cuda.empty_cache()

    cloud = Reader("cloud")
    arms = [f"{m}_{b}" for m in ("expand", "rerank") for b in BUDGETS]
    for i, c in enumerate(todo):
        for a in arms:
            c[f"evidence_{a}"] = cloud.answer(local_context(c, 2400) + f"\nOn-site evidence lines:\n{c[f'ev_{a}']}" + CLOUD)
        if (i + 1) % 100 == 0:
            print(f"progress cloud {i + 1}/{len(todo)}", flush=True)

    Path("ga-guided.jsonl").write_text("".join(json.dumps(
        {k: c[k] for k in ("dataset", "patient_id", "gold", "correct", "wide", "terms",
                           *[f"evidence_{b}" for b in BUDGETS], *[f"ev_{b}" for b in BUDGETS],
                           *[f"evidence_{a}" for a in arms], *[f"ev_{a}" for a in arms])}) + "\n" for c in todo))
    for ds in ("SH", "LH"):
        rows = [c for c in todo if c["dataset"] == ds]
        pids = sorted({r["patient_id"] for r in rows})
        by_p = {p: np.array([i for i, r in enumerate(rows) if r["patient_id"] == p]) for p in pids}
        rng = np.random.default_rng(20261122)
        boots = [np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
        wide = np.array([r["wide"] == r["gold"] for r in rows], int)
        for a in ["wide"] + [f"evidence_{b}" for b in BUDGETS] + [f"evidence_{a}" for a in arms]:
            ev = a.replace("evidence_", "ev_")
            h = np.array([r[a] == r["gold"] for r in rows], int)
            d = h - wide
            print(json.dumps({"dataset": ds, "n_disagreements": len(rows), "arm": a, "accuracy": float(h.mean()),
                              "vs_wide": float(d.mean()),
                              "vs_wide_ci": np.quantile([d[b].mean() for b in boots], [.025, .975]).tolist(),
                              **({"gold_text_in_evidence": float(np.mean([r["correct"][:50].lower() in r[ev].lower() for r in rows])),
                                  "mean_bytes": float(np.mean([len(r[ev].encode()) for r in rows]))} if ev in rows[0] else {})}),
                  flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

"""Dataset-agnostic evidence escalation on two datasets.
SH: 817 held-out cc-dx items (local/cloud_initial/wide answers reused from run 37319c69).
LH: LongHealth v5, all 400 questions (20 patients x 20), answers computed here with the same prompts.
On disagreements, the 9B gets its compact view + generic_lookup evidence (budgets 400 and 800 chars)."""
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from generic_lookup import SEP, lookup
import sh_onset_scale as scale

EDGE = "\nUse local evidence. Answer with one option letter."
CLOUD = "\nUse the supplied evidence. Answer with one option letter."
PRIOR = Path.home() / "tah/engine/runs/37319c69-9a86-4c5c-9a15-05a6cd136d70/repo/disclosure_pilot/end2end.jsonl"
BUDGETS = (400, 800)


def sh_cases():
    prior = [json.loads(l) for l in PRIOR.read_text().splitlines()]
    out = []
    for it, row in zip(scale.build_items(), prior):
        assert (it["patient_id"], it["gold"]) == (row["patient_id"], row["gold"])
        out.append({"dataset": "SH", "patient_id": it["patient_id"], "documents": it["documents"], "gold": it["gold"],
                    "correct": it["options"]["ABCDE".index(it["gold"])],
                    "question": f"What was the chief complaint at the encounter where {it['name']} was first "
                                "documented for this patient?",
                    "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", it["options"])),
                    "local": row["local"], "cloud_initial": row["cloud_initial"], "wide": row["wide"]})
    assert len(out) == 817
    return out


def lh_cases():
    data = json.loads((Path.home() / "tah/datasets/longhealth/benchmark_v5.json").read_text())
    out = []
    for pid, p in data.items():
        docs = SEP.join(p["texts"][k] for k in sorted(p["texts"], key=lambda k: int(k.split("_")[1])))
        for q in p["questions"]:
            opts = [q[f"answer_{l}"] for l in "abcde"]
            out.append({"dataset": "LH", "patient_id": pid, "documents": docs, "question": q["question"],
                        "options": "\n".join(f"{L}: {o}" for L, o in zip("ABCDE", opts)),
                        "gold": "ABCDE"[opts.index(q["correct"])], "correct": q["correct"]})
    assert len(out) == 400
    return out


def answer_all(role, prompts, tag):
    r = Reader(role)
    out = []
    for i, p in enumerate(prompts):
        out.append(r.answer(p))
        if (i + 1) % 100 == 0:
            print(f"progress {tag} {i + 1}/{len(prompts)}", flush=True)
    del r; gc.collect(); torch.cuda.empty_cache()
    return out


def report(rows, name):
    pids = sorted({r["patient_id"] for r in rows})
    by_p = {p: np.array([i for i, r in enumerate(rows) if r["patient_id"] == p]) for p in pids}
    rng = np.random.default_rng(20261122)
    boots = [np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
    dis = np.array([r["local"] != r["cloud_initial"] for r in rows])
    arms = ["local", "cloud_initial", "wide", "fallback"] + [f"evidence_{b}" for b in BUDGETS]
    print(json.dumps({"dataset": name, "n": len(rows), "disagreements": int(dis.sum()),
                      "gold_text_in_evidence": {b: float(np.mean([r[f"recall_{b}"] for r in rows if r["dis"]]))
                                                for b in BUDGETS},
                      "mean_extra_bytes_on_disagreement": {"wide": float(np.mean([r["wide_extra"] for r in rows if r["dis"]])),
                                                           **{b: float(np.mean([r[f"bytes_{b}"] for r in rows if r["dis"]]))
                                                              for b in BUDGETS}}}), flush=True)
    for subset, mask in (("all", np.ones(len(rows), bool)), ("disagreements", dis)):
        for arm in arms:
            h = np.array([r[arm] == r["gold"] for r in rows], int)
            d = h - np.array([r["fallback"] == r["gold"] for r in rows], int)
            print(json.dumps({"dataset": name, "subset": subset, "arm": arm, "accuracy": float(h[mask].mean()),
                              "vs_fallback": float(d[mask].mean()),
                              "vs_fallback_ci": np.quantile([d[b][mask[b]].mean() for b in boots], [.025, .975]).tolist()}),
                  flush=True)


def main():
    sh, lh = sh_cases(), lh_cases()
    local = answer_all("edge", [local_context(c) + EDGE for c in lh], "edge-LH")
    for c, a in zip(lh, local):
        c["local"] = a
    for c in sh + lh:
        for b in BUDGETS:
            c[f"ev_{b}"] = lookup(c["documents"], c["question"], "", b)
    cloud_prompts = [local_context(c, 2400) + CLOUD for c in lh] + [local_context(c) + CLOUD for c in lh]
    r = Reader("cloud")
    lh_ci = [r.answer(p) for p in cloud_prompts[:400]]
    lh_wide = [r.answer(p) for p in cloud_prompts[400:]]
    print("progress cloud-LH baseline 800/800", flush=True)
    for c, ci, w in zip(lh, lh_ci, lh_wide):
        c["cloud_initial"], c["wide"] = ci, w
    for c in sh + lh:
        c["dis"] = c["local"] != c["cloud_initial"]
        c["fallback"] = c["wide"] if c["dis"] else c["local"]
        c["wide_extra"] = len(local_context(c).encode()) - len(local_context(c, 2400).encode())
    todo = [c for c in sh + lh if c["dis"]]
    for i, c in enumerate(todo):
        for b in BUDGETS:
            c[f"evidence_{b}"] = r.answer(local_context(c, 2400) + f"\nOn-site evidence lines:\n{c[f'ev_{b}']}" + CLOUD)
        if (i + 1) % 100 == 0:
            print(f"progress cloud-evidence {i + 1}/{len(todo)}", flush=True)
    for c in sh + lh:
        for b in BUDGETS:
            if not c["dis"]:
                c[f"evidence_{b}"] = c["local"]
            c[f"bytes_{b}"] = len(c[f"ev_{b}"].encode())
            c[f"recall_{b}"] = c["correct"][:50].lower() in c[f"ev_{b}"].lower()
    keep = ("dataset", "patient_id", "gold", "local", "cloud_initial", "wide", "fallback", "dis", "wide_extra",
            *[f"{k}_{b}" for k in ("evidence", "bytes", "recall", "ev") for b in BUDGETS])
    Path("ga-eval.jsonl").write_text("".join(json.dumps({k: c[k] for k in keep}) + "\n" for c in sh + lh))
    report(sh, "SH"); report(lh, "LH")


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

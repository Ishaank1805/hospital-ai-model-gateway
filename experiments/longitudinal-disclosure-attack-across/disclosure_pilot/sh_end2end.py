"""Held-out end-to-end test: 817 cc-dx items from 294 unseen Synthetic Hospital patients (same builder and seed
as sh_onset_scale.py). Same prompts as the pilot (consult.py, ad7f55b): edge 2B on the 6500-char local view;
cloud 9B on the 2400-char compact view (initial) and on the 6500-char view (full-context fallback).
Policies on disagreements: fallback (escalate all), onset-else-cloud (zero escalation), onset-else-escalate."""
import gc
import json
import os
import re

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from edge_diagnosis import COMPLAINT
from edge_encounter import encounters
from edge_onset import pmh, onset
import sh_onset_scale as scale

EDGE_SUFFIX = "\nUse local evidence. Answer with one option letter."
CLOUD_SUFFIX = "\nUse the supplied evidence. Answer with one option letter."


def onset_pick(case):
    name = re.search(r"encounter where (.+?) was first documented", case["question"])[1]
    needle = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
    notes = encounters(case)
    date = onset(notes, [bool(needle.search(pmh(n))) for _, n in notes])
    cc = next((COMPLAINT.search(n)[1].strip() for d, n in notes if d == date and COMPLAINT.search(n)), None)
    match = [o[0] for o in case["options"].splitlines() if cc and " ".join(o[3:].split()) == " ".join(cc.split())]
    return match[0] if len(match) == 1 else None


def run(role, prompts, tag):
    reader = Reader(role)
    out = []
    for i, p in enumerate(prompts):
        out.append(reader.answer(p))
        if (i + 1) % 50 == 0:
            print(f"progress {tag} {i + 1}/{len(prompts)}", flush=True)
    del reader
    gc.collect(); torch.cuda.empty_cache()
    return out


def main():
    items = scale.build_items()
    cases = [{**it, "question": f"What was the chief complaint at the encounter where {it['name']} was first "
                                "documented for this patient?",
              "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", it["options"]))} for it in items]
    print(json.dumps({"items": len(cases), "patients": len({c["patient_id"] for c in cases})}), flush=True)
    local = run("edge", [local_context(c) + EDGE_SUFFIX for c in cases], "edge")
    cloud = run("cloud", [local_context(c, 2400) + CLOUD_SUFFIX for c in cases] +
                [local_context(c) + CLOUD_SUFFIX for c in cases], "cloud")
    initial, wide = cloud[:len(cases)], cloud[len(cases):]
    rows = []
    for c, l, ci, w in zip(cases, local, initial, wide):
        pick, dis = onset_pick(c), l != ci
        rows.append({"patient_id": c["patient_id"], "split": c["split"], "gold": c["gold"], "local": l,
                     "cloud_initial": ci, "wide": w, "onset": pick, "disagreement": dis,
                     "fallback": w if dis else l,
                     "onset_else_cloud": (pick or ci) if dis else l,
                     "onset_else_escalate": (pick or w) if dis else l,
                     "escalate_fallback": dis, "escalate_onset": dis and pick is None})
    with open("end2end.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    pids = sorted({r["patient_id"] for r in rows})
    by_p = {p: np.array([i for i, r in enumerate(rows) if r["patient_id"] == p]) for p in pids}
    rng = np.random.default_rng(20261122)
    boots = [np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
    hit = {a: np.array([r[a] == r["gold"] for r in rows], int)
           for a in ("local", "cloud_initial", "wide", "fallback", "onset_else_cloud", "onset_else_escalate")}
    for subset, mask in (("all", np.ones(len(rows), bool)), ("disagreements", np.array([r["disagreement"] for r in rows]))):
        idx = np.flatnonzero(mask)
        print(json.dumps({"subset": subset, "n": len(idx),
                          "escalations": {"fallback": int(sum(rows[i]["escalate_fallback"] for i in idx)),
                                          "onset_else_escalate": int(sum(rows[i]["escalate_onset"] for i in idx)),
                                          "onset_else_cloud": 0}}), flush=True)
        for arm, h in hit.items():
            rep = {"subset": subset, "arm": arm, "accuracy": float(h[idx].mean())}
            for ref in ("fallback", "cloud_initial"):
                d = h - hit[ref]
                ds = [d[b][mask[b]].mean() for b in boots]
                rep[f"vs_{ref}"] = {"gain": float(d[idx].mean()), "rescues": int((d[idx] > 0).sum()),
                                    "regressions": int((d[idx] < 0).sum()),
                                    "patient_cluster_95ci": np.quantile(ds, [.025, .975]).tolist()}
            print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

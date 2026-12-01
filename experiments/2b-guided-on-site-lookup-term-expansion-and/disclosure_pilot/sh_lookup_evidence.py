"""Lookup evidence to the models on held-out disagreements (519 of 817; rows from run 37319c69).
The on-site lookup's result is given as evidence; the model makes the final choice.
  full     : located encounter date, PMH evidence date, and that encounter's chief complaint
  no_cc    : located encounter date and PMH evidence date only (model must find the complaint itself)
2B sees its 6500-char local view + evidence; 9B sees the 2400-char compact view it already received + evidence.
The extra bytes sent to the cloud are the evidence text only."""
import gc
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from consult import Reader
from context_view import local_context
from edge_diagnosis import COMPLAINT
from edge_encounter import encounters
from edge_onset import pmh
import sh_onset_scale as scale

PRIOR = Path.home() / "tah/engine/runs/37319c69-9a86-4c5c-9a15-05a6cd136d70/repo/disclosure_pilot/end2end.jsonl"
SUFFIX = "\nUse the supplied evidence. Answer with one option letter."


def evidence(case, name, with_cc):
    needle = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
    notes = encounters(case)
    first = next((i for i, (_, n) in enumerate(notes) if needle.search(pmh(n))), None)
    if first is None:
        return f"\nOn-site lookup: {name} was not found in any PAST MEDICAL HISTORY section."
    date, note = notes[max(first - 1, 0)]
    text = (f"\nOn-site lookup: {name} first appears in PAST MEDICAL HISTORY at the {notes[first][0]} encounter, "
            f"so it was likely first documented at the preceding encounter on {date}.")
    if with_cc:
        cc = COMPLAINT.search(note)
        text += f" Chief complaint recorded at the {date} encounter: {cc[1].strip() if cc else 'unavailable'}."
    return text


def main():
    items = scale.build_items()
    prior = [json.loads(l) for l in PRIOR.read_text().splitlines()]
    assert len(prior) == len(items) == 817
    cases = []
    for it, row in zip(items, prior):
        assert (it["patient_id"], it["gold"]) == (row["patient_id"], row["gold"])
        if row["disagreement"]:
            q = f"What was the chief complaint at the encounter where {it['name']} was first documented for this patient?"
            cases.append(({**it, "question": q, "options": "\n".join(f"{l}: {o}" for l, o in zip("ABCDE", it["options"]))}, row))
    assert len(cases) == 519
    ev = {k: [evidence(c, c["name"], k == "full") for c, _ in cases] for k in ("full", "no_cc")}
    results = {}
    for role, view in (("edge", lambda c: local_context(c)), ("cloud", lambda c: local_context(c, 2400))):
        reader = Reader(role)
        for k in ev:
            out = []
            for i, ((c, _), e) in enumerate(zip(cases, ev[k])):
                out.append(reader.answer(view(c) + e + SUFFIX))
                if (i + 1) % 100 == 0:
                    print(f"progress {role}-{k} {i + 1}/519", flush=True)
            results[f"{role}_{k}"] = out
        del reader
        gc.collect(); torch.cuda.empty_cache()

    rows = [{**{k: r[k] for k in ("patient_id", "gold", "local", "cloud_initial", "wide", "onset",
                                  "onset_else_cloud", "onset_else_escalate")},
             **{a: results[a][i] for a in results},
             "evidence_bytes_full": len(ev["full"][i].encode()), "evidence_bytes_no_cc": len(ev["no_cc"][i].encode())}
            for i, (_, r) in enumerate(cases)]
    Path("lookup-evidence.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"n": 519, "mean_extra_cloud_bytes": {k: float(np.mean([r[f"evidence_bytes_{k}"] for r in rows]))
                                                           for k in ev},
                      "wide_extra_bytes_ref": 6500 - 2400}), flush=True)
    pids = sorted({r["patient_id"] for r in rows})
    by_p = {p: np.array([i for i, r in enumerate(rows) if r["patient_id"] == p]) for p in pids}
    rng = np.random.default_rng(20261122)
    boots = [np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
    located = np.array([r["onset"] is not None for r in rows])
    for arm in ("local", "cloud_initial", "wide", "onset_else_cloud", "onset_else_escalate", *results):
        h = np.array([r[arm] == r["gold"] for r in rows], int)
        rep = {"arm": arm, "accuracy": h.mean(), "acc_located": h[located].mean(), "acc_unlocated": h[~located].mean()}
        for ref in ("wide", "onset_else_cloud"):
            d = h - np.array([r[ref] == r["gold"] for r in rows], int)
            rep[f"vs_{ref}"] = {"gain": d.mean(), "patient_cluster_95ci":
                                np.quantile([d[b].mean() for b in boots], [.025, .975]).tolist()}
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

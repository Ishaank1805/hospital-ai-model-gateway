"""Problem-list onset locator: the diagnosing encounter precedes the first note whose
PAST MEDICAL HISTORY lists the target. All local; no second cloud call."""
import json
import re
from pathlib import Path

import numpy as np
import torch

from consult import Reader, load_cases, prior_rows
from edge_diagnosis import NAME, COMPLAINT
from edge_encounter import encounters

PMH = re.compile(r"(?ms)^PAST MEDICAL HISTORY:(.*?)(?=^[A-Z][A-Z /&_-]{2,48}:|\Z)")


def pmh(note):
    m = PMH.search(note)
    return " ".join(m[1].split())[:700] if m else ""


def onset(notes, flags):
    first = next((i for i, f in enumerate(flags) if f), None)
    return None if first is None else notes[max(first - 1, 0)][0]


def main():
    cases, reader, out = load_cases(), Reader("edge"), []
    todo = [(c, r) for c, r in zip(cases, prior_rows(cases)) if c["kind"] == "cc-dx" and r["disagreement"]]
    for step, (case, row) in enumerate(todo):
        name = NAME.search(case["question"])[1]
        needle = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
        notes = encounters(case)
        gold_date = next(d for d, n in notes if case["correct"][:40].lower() in n.lower())  # scoring only
        edge_yes = [reader.answer(f"Past medical history list:\n{pmh(n) or '(none)'}\n\nDoes this list include "
                                  f"{name} (or a clearly equivalent diagnosis)?\nA: Yes\nB: No\nAnswer A or B.",
                                  options=2) == "A" for _, n in notes]
        dates = {"rule_onset": onset(notes, [bool(needle.search(pmh(n))) for _, n in notes]),
                 "edge_onset": onset(notes, edge_yes)}
        dates["hybrid_onset"] = dates["rule_onset"] or dates["edge_onset"]
        record = {k: row[k] for k in ("gold", "local", "cloud_initial", "longer_context_fallback")}
        record["gold_date"] = gold_date
        for arm, date in dates.items():
            cc = next((COMPLAINT.search(n)[1].strip() for d, n in notes if d == date and COMPLAINT.search(n)), None)
            record[f"{arm}_date"], record[f"{arm}_found"] = date, date == gold_date
            record[arm] = reader.answer(f"{case['question']}\n{case['options']}\nLocally extracted chief complaint "
                                        f"at that encounter: {cc or 'unavailable'}\nAnswer with one option letter.") \
                if cc else row["cloud_initial"]  # no local candidate: keep the compact cloud answer
        out.append(record)
        print(f"progress {step + 1}/{len(todo)}", flush=True)

    assert len(out) == 52
    Path("local-onset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    draws = np.random.default_rng(20261).integers(52, size=(10000, 52))
    for arm in ("local", "cloud_initial", "longer_context_fallback", "rule_onset", "edge_onset", "hybrid_onset"):
        hit = np.array([r[arm] == r["gold"] for r in out], dtype=int)
        rep = {"arm": arm, "accuracy": hit.mean()}
        if f"{arm}_found" in out[0]:
            rep["locator_accuracy"] = float(np.mean([r[f"{arm}_found"] for r in out]))
            rep["located"] = int(sum(r[f"{arm}_date"] is not None for r in out))
        for ref in ("cloud_initial", "longer_context_fallback"):
            d = hit - np.array([r[ref] == r["gold"] for r in out], dtype=int)
            rep[f"vs_{ref}"] = {"gain": d.mean(), "rescues": int((d > 0).sum()), "regressions": int((d < 0).sum()),
                                "paired_95ci": np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist()}
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

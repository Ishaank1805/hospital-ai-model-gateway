"""Problem-list onset locator with exact local complaint-to-option matching (CPU only).
Policies on the 52 fixed diagnosis disagreements; no extra cloud call unless stated."""
import json
import re
from pathlib import Path

import sys
import types

import numpy as np

# CPU-only: consult imports model classes at module level, but no model is loaded here.
sys.modules.setdefault("transformers", types.SimpleNamespace(AutoModelForImageTextToText=None, AutoTokenizer=None))

from consult import load_cases, prior_rows
from edge_diagnosis import NAME, COMPLAINT
from edge_encounter import encounters
from edge_onset import pmh, onset


def main():
    cases = load_cases()
    out, coverage = [], []
    for case, row in zip(cases, prior_rows(cases)):
        if case["kind"] != "cc-dx":
            continue
        needle = re.compile(r"(?<!\w)" + re.escape(NAME.search(case["question"])[1]) + r"(?!\w)", re.I)
        notes = encounters(case)
        date = onset(notes, [bool(needle.search(pmh(n))) for _, n in notes])
        cc = next((COMPLAINT.search(n)[1].strip() for d, n in notes if d == date and COMPLAINT.search(n)), None)
        match = [o[0] for o in case["options"].splitlines() if cc and o[3:].strip() == cc]
        pick = match[0] if len(match) == 1 else None
        coverage.append({"located": pick is not None, "correct": pick == row["gold"]})
        if not row["disagreement"]:
            continue
        out.append({**{k: row[k] for k in ("gold", "local", "cloud_initial", "longer_context_fallback")},
                    "onset_pick": pick,
                    "onset_else_cloud": pick or row["cloud_initial"],
                    "onset_else_escalate": pick or row["longer_context_fallback"]})
    assert len(out) == 52 and len(coverage) == 80
    print(json.dumps({"all_cc_dx": 80, "located": sum(c["located"] for c in coverage),
                      "correct_when_located": sum(c["correct"] for c in coverage)}))
    Path("onset-exact.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    located = [r for r in out if r["onset_pick"]]
    print(json.dumps({"disagreements_located": len(located),
                      "precision_when_located": float(np.mean([r["onset_pick"] == r["gold"] for r in located]))}))
    draws = np.random.default_rng(20261).integers(52, size=(10000, 52))
    for arm in ("local", "cloud_initial", "longer_context_fallback", "onset_else_cloud", "onset_else_escalate"):
        hit = np.array([r[arm] == r["gold"] for r in out], dtype=int)
        rep = {"arm": arm, "accuracy": hit.mean(),
               "full_context_escalations": {"longer_context_fallback": 52,
                                            "onset_else_escalate": 52 - len(located)}.get(arm, 0)}
        for ref in ("cloud_initial", "longer_context_fallback"):
            d = hit - np.array([r[ref] == r["gold"] for r in out], dtype=int)
            rep[f"vs_{ref}"] = {"gain": d.mean(), "rescues": int((d > 0).sum()), "regressions": int((d < 0).sum()),
                                "paired_95ci": np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist()}
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()

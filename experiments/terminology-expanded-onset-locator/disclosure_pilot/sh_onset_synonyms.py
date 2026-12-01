"""Terminology-expanded onset locator on the 817 held-out items: the frozen rule, but the PAST MEDICAL HISTORY
match also accepts the diagnosis's SNOMED and ICD-10 descriptions from the hospital's local terminology table
(diagnoses table). CPU only; no model, nothing leaves the site."""
import glob
import json
import os
import re
import sqlite3
import sys
import types

import numpy as np

sys.modules.setdefault("transformers", types.SimpleNamespace(AutoModelForImageTextToText=None, AutoTokenizer=None))
from edge_diagnosis import COMPLAINT  # noqa: E402
from edge_encounter import encounters  # noqa: E402
from edge_onset import pmh, onset  # noqa: E402
import sh_onset_scale as scale  # noqa: E402


def variants(*names):
    out = set()
    for n in names:
        if not n:
            continue
        n = " ".join(n.split())
        out |= {n, re.sub(r"\s*\(.*?\)", "", n).strip(), re.split(r",", n)[0].strip()}
    return [v for v in out if len(v) >= 4]


def pick(item, names):
    pats = [re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)", re.I) for v in names]
    notes = encounters({"documents": item["documents"]})
    date = onset(notes, [any(p.search(pmh(n)) for p in pats) for _, n in notes])
    cc = next((COMPLAINT.search(n)[1].strip() for d, n in notes if d == date and COMPLAINT.search(n)), None)
    m = [l for l, o in zip("ABCDE", item["options"]) if cc and " ".join(o.split()) == " ".join(cc.split())]
    return m[0] if len(m) == 1 else None


def main():
    db, = glob.glob(os.path.expanduser("~/tah/datasets/synthetic-hospital/*/benchmark_v1.3.db"))
    terms = {d: (s, i) for d, s, i in sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute(
        "select diagnosis_id, snomed_desc, icd10_desc from diagnoses")}
    items = scale.build_items()
    rows = []
    for it in items:
        base = pick(it, variants(it["name"]))
        syn = pick(it, variants(it["name"], *terms.get(it["did"], ())))
        rows.append({"patient_id": it["patient_id"], "gold": it["gold"], "base": base, "syn": syn,
                     "literal": bool(re.search(r"(?<!\w)" + re.escape(it["name"]) + r"(?!\w)", it["documents"], re.I))})
    pids = sorted({r["patient_id"] for r in rows})
    by_p = {p: np.array([i for i, r in enumerate(rows) if r["patient_id"] == p]) for p in pids}
    rng = np.random.default_rng(20261122)
    boots = [np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))]) for _ in range(2000)]
    for arm in ("base", "syn"):
        loc = np.array([r[arm] is not None for r in rows]); cor = np.array([r[arm] == r["gold"] for r in rows])
        ci = lambda f: np.quantile([f(b) for b in boots], [.025, .975]).tolist()
        print(json.dumps({"arm": arm, "n": len(rows), "coverage": loc.mean(), "coverage_ci": ci(lambda b: loc[b].mean()),
                          "precision": cor.sum() / loc.sum(), "precision_ci": ci(lambda b: cor[b].sum() / loc[b].sum()),
                          "no_literal_coverage": float(loc[[not r["literal"] for r in rows]].mean())}), flush=True)
    with open("onset-synonyms.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()

"""Escalation-pattern leakage (related-work idea 3; second review optional 3), round-16 Part B set.

The provider sees, per patient, how many calls it received and how many escalated to the whole record, even without
reading them. For every diagnosis category held by at least 10 of the 100 patients, the AUC of the number of
whole-record escalations (and of calls) as a score for "has a diagnosis in this category"; null: the same AUC with
patient labels permuted 1,000 times (seeded); reported as the share of categories whose AUC exceeds the null's 95th
percentile.

  python scripts/escalation_pattern.py <round-16 output dir> <synthetic hospital db>
"""
import json, random, sqlite3, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval  # noqa: E402,F401
import cascade_conf as CC  # noqa: E402
import lh_common as L  # noqa: E402
import pipeline  # noqa: E402
import sh_items  # noqa: E402


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    loc, cl = CC.rd(D / "local.jsonl"), CC.rd(D / "cloud.jsonl")
    calls, whole = defaultdict(int), defaultdict(int)
    for it in sh_items.multi(db):
        i = it["id"]
        if pipeline.conf_of(loc[f"{i}|L-whole"]) < 0.95:
            calls[it["patient_id"]] += 1
            whole[it["patient_id"]] += f"{i}|C-whole-red" in cl
        calls.setdefault(it["patient_id"], 0); whole.setdefault(it["patient_id"], 0)
    pids = sorted(calls)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cat = {n.lower(): c for n, c in con.execute("select display_name, category from diagnoses")}
    cats = {}
    for p, prim, com in con.execute(f"select patient_id, primary_diagnoses, comorbidities from longitudinal_patients "
                                    f"where patient_id in ({','.join(pids)})"):
        cats[str(p)] = {cat[d.lower()] for d in json.loads(prim or "[]") + json.loads(com or "[]") if d.lower() in cat}
    rng = random.Random(20261120)
    out = {"patients": len(pids), "mean_calls": sum(calls.values()) / len(pids), "mean_whole": sum(whole.values()) / len(pids)}
    for feat, f in (("whole-record escalations", whole), ("calls", calls)):
        rows = []
        for c in sorted({c for v in cats.values() for c in v}):
            y = [c in cats.get(p, set()) for p in pids]
            if sum(y) < 10 or sum(y) > len(pids) - 10:
                continue
            s = [f[p] for p in pids]
            a = auc(s, y)
            null = sorted(abs(auc(s, rng.sample(y, len(y))) - 0.5) for _ in range(1000))
            rows.append({"category": c, "patients": sum(y), "auc": a, "beyond_null_95": abs(a - 0.5) > null[949]})
        out[feat] = {"categories": len(rows), "share_beyond_null": sum(r["beyond_null_95"] for r in rows) / max(1, len(rows)),
                     "max_abs_auc_minus_half": max((abs(r["auc"] - 0.5) for r in rows), default=None), "rows": rows}
        print(f"{feat}: {len(rows)} categories; beyond permutation null (two-sided 5%): {out[feat]['share_beyond_null']:.2f}; "
              f"max |AUC - 0.5| {out[feat]['max_abs_auc_minus_half']:.3f}")
    (D / "escalation-pattern.json").write_text(json.dumps(out, indent=1))

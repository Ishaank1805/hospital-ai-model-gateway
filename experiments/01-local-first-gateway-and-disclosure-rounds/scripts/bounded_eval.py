"""Rounds 10 and 11 evaluation (docs/prereg_draft_retrieval.md): the fixed bounded policy on pipeline outputs.

Policy: local answer if confidence ≥ 0.95; else the cloud answers the 5% draft cut and the local answer is kept if they
agree; else the cloud answers the 20% contrast cut. The whole record is never sent.

  python scripts/bounded_eval.py fresh2 <out dir> <synthetic hospital db>
  python scripts/bounded_eval.py orders <out dir>          (reads <out dir>/order1, <out dir>/order2)
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import cascade_conf as CC  # noqa: E402
import draft_retrieval as DR  # noqa: E402
import lh_common as L  # noqa: E402
import per_patient as PP  # noqa: E402
import round8_eval as E  # noqa: E402
import sh_items  # noqa: E402


def evaluate(items, D):
    local, cloud, drafts = CC.rd(D / "local-whole.jsonl"), CC.rd(D / "cloud.jsonl"), CC.rd(D / "drafts.jsonl")
    rows = PP.prepare(items, local, cloud, cloud, drafts, local, (0.05,))
    E.add_contrast(rows, items, cloud, drafts)
    policy = lambda r: r["L"] if (r["conf"] >= 0.95 or r["L"] == r["C"][0.05]) else r["C"]["con0.2"]
    h = E.paired(rows, policy, lambda r: r["L"])
    res = {"n": len(rows), "patients": len({r["pid"] for r in rows}),
           "escalated": sum(r["conf"] < 0.95 and r["L"] != r["C"][0.05] for r in rows),
           "accuracy": {"local": sum(r["L"] == r["gold"] for r in rows) / len(rows), "policy": sum(policy(r) == r["gold"] for r in rows) / len(rows),
                        "cloud whole": sum(r["W"] == r["gold"] for r in rows) / len(rows)},
           "policy_minus_local": h, "policy_minus_whole": E.paired(rows, policy, lambda r: r["W"]),
           "verdict": "BETTER" if h[1] > 0 else "NOT SHOWN",
           "per_patient": {"bounded policy": PP.replay(rows, "con0.2"), "whole-record fallback": PP.replay(rows, "whole")},
           "local_error_auc": CC.auc(rows)}
    f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    print(f"n={res['n']} patients={res['patients']} escalated={res['escalated']} accuracy " + json.dumps({k: round(v, 3) for k, v in res["accuracy"].items()}))
    print(f"  policy − local {f(h)} -> {res['verdict']}; policy − cloud whole {f(res['policy_minus_whole'])}")
    for k, v in res["per_patient"].items():
        print(f"  {k}: accuracy {v['accuracy']:.3f}, mean share of each patient's record sent {v['patient_share_mean']:.0%}, patients whole sent {v['patients_whole']:.0%}")
    return res


if __name__ == "__main__":
    mode, D = sys.argv[1], Path(sys.argv[2])
    if mode == "fresh2":
        db = sys.argv[3]
        used = {it["patient_id"] for it in sh_items.build(db, splits=("train",))[0]}
        out = {"fresh2": evaluate(sh_items.build(db, splits=("train",), seed=sh_items.SEED + 1, exclude=used)[0], D)}
    else:
        bench = L.load_benchmark(DR.DATA)
        out = {f"order{k}": evaluate(L.build_items(bench, ("T1",), L.SEED + k), D / f"order{k}") for k in (1, 2)}
    (D / "bounded-eval.json").write_text(json.dumps(out, indent=1))

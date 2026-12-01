"""Round 6 evaluation (docs/prereg_draft_retrieval.md, "Round 6"): the confidence + agreement policy at τ = 0.95,
fixed in advance, on fresh Synthetic Hospital train-split patients.

  python scripts/round6_eval.py <round-6 output dir> <synthetic hospital db>
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import cascade_conf as CC  # noqa: E402
import draft_retrieval as DR  # noqa: E402
import sh_items  # noqa: E402

TAU, MARGIN = 0.95, -0.03

if __name__ == "__main__":
    D = Path(sys.argv[1])
    items = sh_items.build(sys.argv[2], splits=("train",))[0]
    local, cloud = CC.rd(D / "local-whole.jsonl"), CC.rd(D / "cloud.jsonl")
    rows = CC.rows_for("SHtrain", items, local, cloud, cloud, CC.rd(D / "drafts.jsonl"), local)
    assert all(r["L"] == r["L_conf_answer"] for r in rows)
    conf_only = lambda r: (r["L"], 0.0) if r["conf"] >= TAU else (r["W"], 1.0)
    pols = {"policy": lambda r: CC.policy(r, TAU), "cascade": lambda r: CC.policy(r, 9), "conf_only": conf_only,
            "whole": lambda r: (r["W"], 1.0), "local": lambda r: (r["L"], 0.0)}
    out = {"n": len(rows), "tau": TAU, "local_error_auc": CC.auc(rows), "policies": {}}
    for k, f in pols.items():
        res = [f(r) for r in rows]
        ci = DR.mean_ci([{"patient_id": r["patient_id"], "loss": float(a == r["gold"])} for (a, _), r in zip(res, rows)])
        out["policies"][k] = {"accuracy": ci[0], "ci": ci[1:], "words_sent": sum(w for _, w in res) / len(rows)}
    paired = lambda key, f, g: DR.mean_ci([{"patient_id": r["patient_id"], "loss": key(f(r), r) - key(g(r), r)} for r in rows])
    acc_key, words_key = (lambda x, r: float(x[0] == r["gold"])), (lambda x, r: x[1])
    a = paired(acc_key, pols["policy"], pols["whole"])
    w1 = paired(words_key, pols["policy"], pols["cascade"])
    w2 = paired(words_key, pols["policy"], pols["conf_only"])
    out["H11"] = {"acc_minus_whole": a, "words_minus_cascade": w1, "words_minus_conf_only": w2,
                  "verdict": "CONFIRMED" if a[1] > MARGIN and w1[2] < 0 and w2[2] < 0 else "NOT SHOWN"}
    (D / "round6-eval.json").write_text(json.dumps(out, indent=1))
    print("| Policy | Accuracy [95% CI] | Words sent |\n|---|---|---:|")
    for k, v in out["policies"].items():
        print(f"| {k} | {v['accuracy']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] | {v['words_sent']:.3f} |")
    f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    print(f"H11: acc − whole {f(a)}; words − cascade {f(w1)}; words − conf-only {f(w2)} -> {out['H11']['verdict']}")
    print(f"local-error AUC {out['local_error_auc']:.3f}")

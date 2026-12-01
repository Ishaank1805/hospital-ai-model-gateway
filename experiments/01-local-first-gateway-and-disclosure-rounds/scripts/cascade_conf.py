"""Round 5 analysis (docs/prereg_draft_retrieval.md, "Round 5"): a local-confidence gate before the cascade.

  python scripts/cascade_conf.py <conf.jsonl> <synthetic hospital db>

Uses committed answers: LongHealth L/cloud from round 3 (cloud whole from the main study), Synthetic Hospital from
round 4. The threshold is chosen on one dataset and evaluated on the other. CPU only.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import lh_common as L  # noqa: E402
import draft_retrieval as DR  # noqa: E402
import round2 as R2  # noqa: E402
import sh_items  # noqa: E402

GRID = [round(0.5 + 0.05 * k, 2) for k in range(10)] + [0.99, 0.995, 0.999]
SLACK, MARGIN = 0.01, -0.03
R = ROOT / "reports/draft-retrieval"
rd = lambda p: {json.loads(l)["key"]: json.loads(l) for l in open(p)}


def rows_for(name, items, local, cloud, whole, drafts, conf):
    out = []
    for it in items:
        sents, order, _ = R2.bm25_order(it["documents"], it["question"] + "\n" + drafts[it["id"]]["text"])
        gate_words = L.disclosure(it["documents"], R2.structured(it["documents"], sents,
                                  R2.fill(sents, order, 0.05, R2.context_units(it["documents"], sents))))[0]
        lp = conf[it["id"]].get("letter_probs") or {}
        ch = L.choice(conf[it["id"]]["text"])
        z = sum(v for k, v in lp.items() if k in "ABCDE") or 1.0
        out.append({"patient_id": f"{name}:{it['patient_id']}", "gold": DR.letter_of(it), "L": L.choice(local[it["id"]]["text"]),
                    "L_conf_answer": ch, "conf": lp.get(ch, 0.0) / z if ch else 0.0,
                    "gate": L.choice(cloud[f"{it['id']}|C-ctxd@0.05"]["text"]), "W": L.choice(whole[f"{it['id']}|C-whole"]["text"]),
                    "gate_words": gate_words})
    return out


def policy(r, tau):
    """(answer, words sent) for one item under π(τ); τ > 1 means the plain cascade."""
    if r["conf"] >= tau:
        return r["L"], 0.0
    if r["L"] == r["gate"]:
        return r["L"], r["gate_words"]
    return r["W"], r["gate_words"] + 1.0


def score(rows, tau):
    res = [policy(r, tau) for r in rows]
    return sum(a == r["gold"] for (a, _), r in zip(res, rows)) / len(rows), sum(w for _, w in res) / len(rows)


def pick(rows):
    whole = sum(r["W"] == r["gold"] for r in rows) / len(rows)
    ok = [(score(rows, t)[1], t) for t in GRID if score(rows, t)[0] >= whole - SLACK]
    return min(ok)[1] if ok else 1.01


def auc(rows):
    pos = [r["conf"] for r in rows if r["L"] != r["gold"]]; neg = [r["conf"] for r in rows if r["L"] == r["gold"]]
    return sum((n > p) + 0.5 * (n == p) for p in pos for n in neg) / (len(pos) * len(neg)) if pos and neg else None


if __name__ == "__main__":
    conf = rd(sys.argv[1])
    lh = L.build_items(L.load_benchmark(DR.DATA), tasks=("T1",))
    sh = sh_items.build(sys.argv[2])[0]
    data = {"LongHealth": rows_for("LH", lh, rd(R / "round3/local-whole.jsonl"), rd(R / "round3/cloud.jsonl"),
                                   rd(R / "main/cloud.jsonl"), rd(R / "round3/drafts.jsonl"), conf),
            "SyntheticHospital": rows_for("SH", sh, rd(R / "round4/local-whole.jsonl"), rd(R / "round4/cloud.jsonl"),
                                          rd(R / "round4/cloud.jsonl"), rd(R / "round4/drafts.jsonl"), conf)}
    summary = {}
    for target, source in (("LongHealth", "SyntheticHospital"), ("SyntheticHospital", "LongHealth")):
        rows, tau = data[target], pick(data[source])
        same = sum(r["L"] == r["L_conf_answer"] for r in rows) / len(rows)
        acc_ci = DR.mean_ci([{"patient_id": r["patient_id"], "loss": float(policy(r, tau)[0] == r["gold"]) - float(r["W"] == r["gold"])} for r in rows])
        words_ci = DR.mean_ci([{"patient_id": r["patient_id"], "loss": policy(r, tau)[1] - policy(r, 9)[1]} for r in rows])
        acc, words = score(rows, tau)
        verdict = "NON-INFERIOR AND CHEAPER" if acc_ci[1] > MARGIN and words_ci[2] < 0 else "NOT SHOWN"
        summary[target] = {"tau_from_" + source: tau, "accuracy": acc, "words_sent": words,
                           "minus_whole": acc_ci, "words_minus_cascade": words_ci, "verdict": verdict,
                           "answered_locally": sum(r["conf"] >= tau for r in rows) / len(rows), "local_error_auc": auc(rows),
                           "L_reproduced": same, "cascade": score(rows, 9), "whole": sum(r["W"] == r["gold"] for r in rows) / len(rows),
                           "curve": {str(t): score(rows, t) for t in GRID}}
        print(f"{target}: tau={tau} (chosen on {source}) acc {acc:.3f} words {words:.3f} | vs whole {acc_ci[0]:+.4f} [{acc_ci[1]:+.4f}, {acc_ci[2]:+.4f}]"
              f" | words vs cascade {words_ci[0]:+.4f} [{words_ci[1]:+.4f}, {words_ci[2]:+.4f}] | {verdict}")
        print(f"   answered locally {summary[target]['answered_locally']:.3f}, local-error AUC {summary[target]['local_error_auc']}, "
              f"L reproduced {same:.3f}, plain cascade {summary[target]['cascade']}")
    (R / "round5-confidence.json").write_text(json.dumps(summary, indent=1))

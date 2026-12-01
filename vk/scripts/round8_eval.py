"""Round 8 evaluation (docs/prereg_draft_retrieval.md, "Round 8"): bounded contrast escalation, per-patient accounting.

  python scripts/round8_eval.py <round-8 output dir> <synthetic hospital db>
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
import round2 as R2  # noqa: E402
import round8 as R8  # noqa: E402
import sh_items  # noqa: E402

R = ROOT / "reports/draft-retrieval"
BUDGET = 0.3


def add_contrast(rows, items, new, drafts):
    """Attach the round-8 cuts and cloud answers to the escalated rows (the only ones that use them)."""
    for r, it in zip(rows, items):
        if f"{it['id']}|C-con@0.2" not in new:
            continue
        sents = L.C.split_sentences(it["documents"])
        con = it["question"] + "\n" + R8.option_text(it, r["L"]) + "\n" + R8.option_text(it, r["C"][0.05])
        for code, q, s in (("con", con, 0.1), ("con", con, 0.2), ("ctxd", it["question"] + "\n" + drafts[it["id"]]["text"], 0.2)):
            order = R2.bm25_order(it["documents"], q)[1]
            r["cut"][f"{code}{s:g}"] = {sents[j][2].strip() for j in R2.fill(sents, order, s, R2.context_units(it["documents"], sents))}
            r["C"][f"{code}{s:g}"] = L.choice(new[f"{it['id']}|C-{code}@{s:g}"]["text"])


def paired(rows, f, g):
    """Patient-cluster bootstrap of accuracy(f) − accuracy(g) over the given rows."""
    return DR.mean_ci([{"patient_id": r["pid"], "loss": float(f(r) == r["gold"]) - float(g(r) == r["gold"])} for r in rows])


if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]; rd = CC.rd; new = rd(D / "cloud.jsonl")
    sets = {"LongHealth": (L.build_items(L.load_benchmark(DR.DATA), tasks=("T1",)), rd(R / "round3/local-whole.jsonl"), rd(R / "round3/cloud.jsonl"),
                           rd(R / "main/cloud.jsonl"), rd(R / "round3/drafts.jsonl"), rd(R / "round5/conf.jsonl")),
            "SyntheticHospital-r6": (sh_items.build(db, splits=("train",))[0], *(rd(R / "round6" / f) for f in
                                     ("local-whole.jsonl", "cloud.jsonl", "cloud.jsonl", "drafts.jsonl", "local-whole.jsonl")))}
    summary = {}
    for name, (items, loc, cl, wh, dr, conf) in sets.items():
        rows = PP.prepare(items, loc, cl, wh, dr, conf, (0.05, 0.1))
        add_contrast(rows, items, new, dr)
        esc = [r for r in rows if "con0.2" in r["C"]]
        h13 = paired(esc, lambda r: r["C"]["con0.2"], lambda r: r["C"]["ctxd0.2"])
        res = {"escalated": len(esc),
               "escalated_accuracy": {k: sum(r["C"][k] == r["gold"] for r in esc) / len(esc) for k in ("con0.1", "con0.2", "ctxd0.2")}
                                     | {"whole": sum(r["W"] == r["gold"] for r in esc) / len(esc), "local": sum(r["L"] == r["gold"] for r in esc) / len(esc)},
               "H13_con20_minus_ctxd20": {"diff_ci": h13, "verdict": "BETTER" if h13[1] > 0 else "NOT SHOWN"}}
        pol = {"local only": None, "escalate to whole": PP.replay(rows, "whole"), "escalate to contrast 20%": PP.replay(rows, "con0.2"),
               "escalate to contrast 10%": PP.replay(rows, "con0.1"), f"escalate to contrast 20%, budget {BUDGET:.0%}": PP.replay(rows, "con0.2", BUDGET),
               "escalate to draft 20%": PP.replay(rows, "ctxd0.2")}
        pol["local only"] = {"accuracy": sum(r["L"] == r["gold"] for r in rows) / len(rows), "patient_share_mean": 0.0}
        res["policies"] = pol
        # H14 needs per-question answers of the budgeted policy: replay it again, recording answers
        answers, sent = [], {}
        for r in rows:
            S = sent.setdefault(r["pid"], set()); n = len(r["all"]); fits = lambda x: len(S | x) / n <= BUDGET + 1e-9
            a, new_s = r["L"], set()
            if r["conf"] < 0.95 and fits(r["cut"][0.05]):
                new_s = set(r["cut"][0.05])
                if r["C"][0.05] != r["L"] and "con0.2" in r["cut"] and fits(new_s | r["cut"]["con0.2"]):
                    new_s |= r["cut"]["con0.2"]; a = r["C"]["con0.2"]
            S |= new_s; answers.append(a)
        h14 = DR.mean_ci([{"patient_id": r["pid"], "loss": float(a == r["gold"]) - float(r["L"] == r["gold"])} for a, r in zip(answers, rows)])
        res["H14_bounded_minus_local"] = {"diff_ci": h14, "verdict": "BETTER" if h14[1] > 0 else "NOT SHOWN"}
        summary[name] = res
        print(f"\n## {name}: {len(esc)} escalated questions")
        print("escalated-question accuracy:", {k: round(v, 3) for k, v in res["escalated_accuracy"].items()})
        print(f"H13 contrast 20% − draft 20% (escalated): {h13[0]:+.4f} [{h13[1]:+.4f}, {h13[2]:+.4f}] {res['H13_con20_minus_ctxd20']['verdict']}")
        print(f"H14 bounded policy − local: {h14[0]:+.4f} [{h14[1]:+.4f}, {h14[2]:+.4f}] {res['H14_bounded_minus_local']['verdict']}")
        print("| Policy | Accuracy | Mean share of each patient's record sent | Patients whole sent |\n|---|---:|---:|---:|")
        for k, v in pol.items():
            print(f"| {k} | {v['accuracy']:.3f} | {v['patient_share_mean']:.0%} | {v.get('patients_whole', 0):.0%} |")
    (D / "round8-eval.json").write_text(json.dumps(summary, indent=1))

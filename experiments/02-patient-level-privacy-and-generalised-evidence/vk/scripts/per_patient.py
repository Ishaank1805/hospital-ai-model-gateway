"""Per-patient disclosure accounting (exploratory, CPU only, committed answers only).

Privacy is per patient: a clinician asks several questions about one record. Each policy is replayed question by
question in benchmark order; for every patient we track the set of record sentences (by text; LongHealth shuffles
document order per question) that have reached the cloud. Reported: accuracy, mean share of each patient's record
sent over all their questions, share of patients with more than half / all of their record sent, and the old
per-question words-sent average. Question and option text, which also reaches the cloud on every cloud call, is
counted separately as the share of questions that made any cloud call.

  python scripts/per_patient.py <synthetic hospital db>
"""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import cascade_conf as CC  # noqa: E402
import draft_retrieval as DR  # noqa: E402
import lh_common as L  # noqa: E402
import round2 as R2  # noqa: E402
import sh_items  # noqa: E402

R = ROOT / "reports/draft-retrieval"
TAU = 0.95
BUDGETS = (0.1, 0.2, 0.3, 0.5)


def prepare(items, local, cloud, whole, drafts, conf, shares):
    """Per item: gold, local answer and confidence, cloud answers, and the sentence texts each cut would send."""
    out = []
    for it in items:
        sents = L.C.split_sentences(it["documents"])
        order = R2.bm25_order(it["documents"], it["question"] + "\n" + drafts[it["id"]]["text"])[1]
        units = R2.context_units(it["documents"], sents)
        cut = {s: {sents[j][2].strip() for j in R2.fill(sents, order, s, units)} for s in shares}
        lp = conf[it["id"]].get("letter_probs") or {}
        ch = L.choice(conf[it["id"]]["text"])
        z = sum(v for k, v in lp.items() if k in "ABCDE") or 1.0
        out.append({"pid": it["patient_id"], "gold": DR.letter_of(it), "L": L.choice(local[it["id"]]["text"]),
                    "conf": lp.get(ch, 0.0) / z if ch else 0.0, "W": L.choice(whole[f"{it['id']}|C-whole"]["text"]),
                    "C": {s: L.choice(cloud[f"{it['id']}|C-ctxd@{s:g}"]["text"]) for s in shares},
                    "cut": cut, "all": {t.strip() for _, _, t in sents}})
    return out


def replay(rows, escalate, budget=None):
    """escalate: 'whole' or a share; budget: max share of a patient's record that may ever be sent."""
    sent, acc, called, per_q = defaultdict(set), 0, 0, []
    for r in rows:
        S, n = sent[r["pid"]], len(r["all"])
        fits = lambda extra: budget is None or len(S | extra) / n <= budget + 1e-9
        ans, new = r["L"], set()
        if r["conf"] < TAU and fits(r["cut"][0.05]):
            called += 1; new = set(r["cut"][0.05])
            if r["C"][0.05] != r["L"]:
                esc = r["all"] if escalate == "whole" else r["cut"][escalate]
                if fits(new | esc):
                    new |= esc; ans = r["W"] if escalate == "whole" else r["C"][escalate]
        S |= new; acc += ans == r["gold"]; per_q.append(len(new) / n)
    shares = [len(sent[p]) / len(next(r["all"] for r in rows if r["pid"] == p)) for p in sent] or [0.0]
    pids = {r["pid"] for r in rows}
    shares += [0.0] * (len(pids) - len(shares))
    return {"accuracy": acc / len(rows), "patient_share_mean": sum(shares) / len(pids),
            "patients_over_half": sum(s > 0.5 for s in shares) / len(pids), "patients_whole": sum(s >= 0.999 for s in shares) / len(pids),
            "words_per_question": sum(per_q) / len(per_q), "questions_with_cloud_call": called / len(rows)}


if __name__ == "__main__":
    db = sys.argv[1]; rd = CC.rd
    sets = {
        "LongHealth": (L.build_items(L.load_benchmark(DR.DATA), tasks=("T1",)), rd(R / "round3/local-whole.jsonl"), rd(R / "round3/cloud.jsonl"),
                       rd(R / "main/cloud.jsonl"), rd(R / "round3/drafts.jsonl"), rd(R / "round5/conf.jsonl"), (0.05, 0.1)),
        "SyntheticHospital-r4": (sh_items.build(db)[0], rd(R / "round4/local-whole.jsonl"), rd(R / "round4/cloud.jsonl"), rd(R / "round4/cloud.jsonl"),
                                 rd(R / "round4/drafts.jsonl"), rd(R / "round5/conf.jsonl"), (0.05, 0.1, 0.2)),
        "SyntheticHospital-r6-fresh": (sh_items.build(db, splits=("train",))[0], *(rd(R / "round6" / f) for f in
                                       ("local-whole.jsonl", "cloud.jsonl", "cloud.jsonl", "drafts.jsonl", "local-whole.jsonl")), (0.05, 0.1)),
    }
    out = {}
    for name, (items, loc, cl, wh, dr, conf, shares) in sets.items():
        rows = prepare(items, loc, cl, wh, dr, conf, shares)
        res = {"local only": {"accuracy": sum(r["L"] == r["gold"] for r in rows) / len(rows), "patient_share_mean": 0.0,
                              "patients_over_half": 0.0, "patients_whole": 0.0, "words_per_question": 0.0, "questions_with_cloud_call": 0.0},
               "cloud whole record": {"accuracy": sum(r["W"] == r["gold"] for r in rows) / len(rows), "patient_share_mean": 1.0,
                                      "patients_over_half": 1.0, "patients_whole": 1.0, "words_per_question": 1.0, "questions_with_cloud_call": 1.0},
               "policy, escalate to whole": replay(rows, "whole")}
        for s in shares[1:]:
            res[f"policy, escalate to {s:.0%} cut"] = replay(rows, s)
        for b in BUDGETS:
            res[f"policy, escalate to whole, patient budget {b:.0%}"] = replay(rows, "whole", b)
            res[f"policy, escalate to {shares[-1]:.0%} cut, patient budget {b:.0%}"] = replay(rows, shares[-1], b)
        out[name] = res
        n_p = len({r["pid"] for r in rows})
        print(f"\n## {name} ({len(rows)} questions, {n_p} patients)\n\n| Policy | Accuracy | Mean share of each patient's record sent | Patients >50% sent | Patients whole sent | Words/question | Questions calling cloud |\n|---|---:|---:|---:|---:|---:|---:|")
        for k, v in res.items():
            print(f"| {k} | {v['accuracy']:.3f} | {v['patient_share_mean']:.0%} | {v['patients_over_half']:.0%} | {v['patients_whole']:.0%} | {v['words_per_question']:.0%} | {v['questions_with_cloud_call']:.0%} |")
    (R / "per-patient-disclosure.json").write_text(json.dumps(out, indent=1))

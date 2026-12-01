"""Round 18 evaluation (docs/prereg_draft_retrieval.md, "Round 18"), plus the fourth review's coverage formula check.

  python scripts/round18_eval.py <round-18 output dir> <synthetic hospital db>
"""
import json, statistics as st, sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import cascade_conf as CC  # noqa: E402
import round16 as R16  # noqa: E402
import round16_eval as E16  # noqa: E402
import round17 as R17  # noqa: E402
import round18 as R18  # noqa: E402
import sh_items  # noqa: E402

R = ROOT / "reports/draft-retrieval"
f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def no_text_pick(cands, prof):
    """Attacker without any text: the candidate most like the others (diagnosis Jaccard, then age closeness)."""
    jac = lambda a, b: len(a & b) / max(1, len(a | b))
    dx = {q: {d.lower() for d in prof[q]["dx"]} for q in cands}
    score = {q: (sum(jac(dx[q], dx[o]) for o in cands if o != q), -sum(abs(prof[q]["age"] - prof[o]["age"]) for o in cands if o != q)) for q in cands}
    best = max(score.values())
    tied = [q for q in cands if score[q] == best]
    return tied


if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    cl, c16, c17 = CC.rd(D / "cloud.jsonl"), CC.rd(R / "round16/cloud.jsonl"), CC.rd(R / "round17/cloud.jsonl")
    prof, A, nm = R18.setup(db)
    out = {"E1": {}, "E2": {}}
    for name, pats in A.items():
        e1 = {}
        for rule in ("dx", "sa"):
            h = {"plain (rounds 16/17)": {}, "other patient's payload": {}, "empty": {}, "no-text CPU": {}}
            for pid in pats:
                cands = R16.hard_candidates(pid, nm[(name, pid)], prof, 10)[0] if rule == "dx" else R17.sa_candidates(pid, nm[(name, pid)], prof, 10)
                ref = c16.get(f"A:{name}:{pid}|H10-plain") if rule == "dx" else c17.get(f"{name}:{pid}|S-sa-plain")
                h["plain (rounds 16/17)"][pid] = E16.hit(ref, cands, pid)
                h["other patient's payload"][pid] = E16.hit(cl.get(f"{name}:{pid}|E1-{rule}-other"), cands, pid)
                h["empty"][pid] = E16.hit(cl.get(f"{name}:{pid}|E1-{rule}-empty"), cands, pid)
                tied = no_text_pick(cands, prof)
                h["no-text CPU"][pid] = (pid in tied) / len(tied)
            r = {arm: st.mean(v.values()) for arm, v in h.items()}
            r["patients"] = len(pats)
            e1[rule] = r
            print(f"E1 {name} decoys {rule}: " + "  ".join(f"{a} {v:.3f}" for a, v in r.items() if a != "patients") + "  (chance 0.10)")
        out["E1"][name] = e1
        e2 = {}
        for arm in ("plain", "strongmask"):
            full = {p: E16.hit(c17.get(f"{name}:{p}|S-sa-{arm}"), R17.sa_candidates(p, nm[(name, p)], prof, 10), p) for p in pats}
            res = {"full registry": st.mean(full.values())}
            for reg in ("half", "cat"):
                h = {p: E16.hit(cl.get(f"{name}:{p}|E2-{reg}-{arm}"), R17.sa_candidates(p, nm[(name, p)], prof, 10), p) for p in pats}
                res[reg] = st.mean(h.values())
                res[f"H34 {reg} - full"] = DR.mean_ci([{"patient_id": p, "loss": h[p] - full[p]} for p in pats])
            e2[arm] = res
            print(f"E2 {name} {arm}: full {res['full registry']:.3f}  half {res['half']:.3f} ({f(res['H34 half - full'])})"
                  f"  categories {res['cat']:.3f} ({f(res['H34 cat - full'])})")
        out["E2"][name] = e2
    # coverage formula: share of patients with a whole-record send vs 1 - (1 - e)^n
    r16 = json.loads((R / "round16/round16-eval.json").read_text())["B"]
    e, obs = r16["all"]["escalated"], r16["per_patient"]["patients_whole_record_sent"]
    counts = {}
    for it in sh_items.multi(db):
        counts[it["patient_id"]] = counts.get(it["patient_id"], 0) + 1
    pred = st.mean(1 - (1 - e) ** c for c in counts.values())
    out["coverage_formula_round16"] = {"escalation_rate": e, "observed": obs, "predicted_1-(1-e)^n": pred}
    print(f"coverage formula, round 16: escalation {e:.3f}; patients with a whole-record send observed {obs:.3f}, predicted {pred:.3f}")
    (D / "round18-eval.json").write_text(json.dumps(out, indent=1))

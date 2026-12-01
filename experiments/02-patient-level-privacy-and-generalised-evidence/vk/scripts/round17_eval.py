"""Round 17 evaluation (docs/prereg_draft_retrieval.md, "Round 17"), plus the third review's CPU diagnostic of the
round-16 decoy sets.

  python scripts/round17_eval.py <round-17 output dir> <synthetic hospital db>
"""
import json, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import cascade_conf as CC  # noqa: E402
import lh_common as L  # noqa: E402
import linkage as LK  # noqa: E402
import round14 as R14  # noqa: E402
import round15 as R15  # noqa: E402
import round16 as R16  # noqa: E402
import round16_eval as E16  # noqa: E402
import round17 as R17  # noqa: E402

R = ROOT / "reports/draft-retrieval"
TAU = R17.TAU
f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def paired(h, a, b):
    both = [p for p in h.get(a, {}) if p in h.get(b, {})]
    return DR.mean_ci([{"patient_id": p, "loss": h[a][p] - h[b][p]} for p in both]) if both else None


if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    cl, c16 = CC.rd(D / "cloud.jsonl"), CC.rd(R / "round16/cloud.jsonl")
    prof = R15.profiles(db)
    reg = LK.registry(db); vocab = set().union(*(dx for *_, dx in reg.values()))
    sets = {s: rows for s, rows in R14.common_rows(db).items() if s != "LH0"}
    nm = {}
    for name, rows in sets.items():
        for r in rows:
            nm.setdefault((name, r["pid"]), set()).update(R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof))
    out = {"diagnostic_round16": {}, "attack": {}, "accuracy": {}}
    # 1. round-16 decoy sets (10 candidates): sex and age match, H26 / H27 split
    A16, _ = R16.part_a_payloads(db, prof)
    for name, pats in A16.items():
        strata = {}
        for pid, arms in pats.items():
            cands, nfull = R16.hard_candidates(pid, nm[(name, pid)], prof, 10)
            dec = [q for q in cands if q != pid]
            sa_ok = all(prof[q]["sex"] == prof[pid]["sex"] and abs(prof[q]["age"] - prof[pid]["age"]) <= 5 for q in dec)
            hit = {arm: E16.hit(c16.get(f"A:{name}:{pid}|H10-{arm}"), cands, pid) for arm in ("plain", "qopts", "masked")}
            for key in ("all", "fully matched" if nfull == 9 else "relaxed", "decoys all same sex, age ±5" if sa_ok else "some decoy differs in sex or age"):
                strata.setdefault(key, {}).setdefault("rows", []).append((pid, hit))
        res = {}
        for key, v in strata.items():
            rows = v["rows"]
            h = {arm: {p: x[arm] for p, x in rows} for arm in ("plain", "qopts", "masked")}
            res[key] = {"patients": len(rows), **{f"top1_{a}": st.mean(h[a].values()) for a in h},
                        "H26_plain_minus_qopts": paired(h, "plain", "qopts"), "H27_masked_minus_plain": paired(h, "masked", "plain")}
        out["diagnostic_round16"][name] = res
        print(f"\n## round-16 decoys, {name}")
        for key, r in res.items():
            print(f"  {key:34} n={r['patients']:3}  plain {r['top1_plain']:.3f} qopts {r['top1_qopts']:.3f} masked {r['top1_masked']:.3f}"
                  f"  H26 {f(r['H26_plain_minus_qopts']) if r['H26_plain_minus_qopts'] else '-'}"
                  f"  H27 {f(r['H27_masked_minus_plain']) if r['H27_masked_minus_plain'] else '-'}")
    # 2. round-17 attacks
    gate = {k.split("|")[0]: L.choice(v["text"]) for k, v in cl.items() if k.endswith("|C-gate-smask")}
    A = R17.payloads(db, prof, gate)
    for name, pats in A.items():
        res = {}
        for rule in ("dx", "sa"):
            h, b, sa_full = {}, {}, []
            for pid, arms in pats.items():
                cands = R16.hard_candidates(pid, nm[(name, pid)], prof, 10)[0] if rule == "dx" else R17.sa_candidates(pid, nm[(name, pid)], prof, 10)
                sa_full.append(all(prof[q]["sex"] == prof[pid]["sex"] and abs(prof[q]["age"] - prof[pid]["age"]) <= 5 for q in cands if q != pid))
                for arm, t in arms.items():
                    rec = cl.get(f"{name}:{pid}|S-{rule}-{arm}")
                    if rec is not None:
                        h.setdefault(arm, {})[pid] = E16.hit(rec, cands, pid)
                        b.setdefault(arm, {})[pid] = E16.baseline(t, cands, pid, prof, vocab)
            r = {"decoy_sets_all_same_sex_age5": st.mean(sa_full),
                 **{arm: {"patients": len(v), "llm_top1": st.mean(v.values()), "string_top1": st.mean(b[arm].values())} for arm, v in h.items()}}
            for a, c in (("strongmask", "plain"), ("strongmask", "masked"), ("medmask", "masked"), ("strongmask", "medmask"), ("plain", "qopts")):
                if a in h and c in h:
                    r[f"{a} - {c}"] = paired(h, a, c)
            res[rule] = r
            print(f"\n## round-17 attack, {name}, decoys '{rule}' (sets all same sex and age ±5: {r['decoy_sets_all_same_sex_age5']:.2f})")
            for arm in h:
                print(f"  {arm:10} n={r[arm]['patients']:3}  LLM {r[arm]['llm_top1']:.3f}  string {r[arm]['string_top1']:.3f}")
            for k, v in r.items():
                if isinstance(v, list):
                    print(f"  {k}: {f(v)}")
        out["attack"][name] = res
    # 3. accuracy of the strong-masked cascade
    for name, rows in sets.items():
        ch = lambda r, c: L.choice(cl[f"{r['item']['id']}|{c}"]["text"])
        pol = {"local": lambda r: r["L"],
               "cascade": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == r["Gred"] else r["Wred"],
               "cascade, strong-masked": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == ch(r, "C-gate-smask") else ch(r, "C-whole-smask")}
        cmp = lambda a, b: DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol[a](r) == r["gold"]) - float(pol[b](r) == r["gold"])} for r in rows])
        e = {"accuracy": {k: sum(p(r) == r["gold"] for r in rows) / len(rows) for k, p in pol.items()},
             "H31_strongmasked_minus_cascade": cmp("cascade, strong-masked", "cascade"),
             "strongmasked_minus_local": cmp("cascade, strong-masked", "local"),
             "escalated_strongmasked": sum(r["conf"] < TAU and r["L"] != ch(r, "C-gate-smask") for r in rows) / len(rows)}
        out["accuracy"][name] = e
        print(f"\n## accuracy, {name}: " + json.dumps({k: round(v, 3) for k, v in e["accuracy"].items()})
              + f"  H31 {f(e['H31_strongmasked_minus_cascade'])}  vs local {f(e['strongmasked_minus_local'])}  escalated {e['escalated_strongmasked']:.3f}")
    (D / "round17-eval.json").write_text(json.dumps(out, indent=1))

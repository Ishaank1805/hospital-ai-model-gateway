"""Round 16 evaluation (docs/prereg_draft_retrieval.md, "Round 16").

  python scripts/round16_eval.py <round-16 output dir> <synthetic hospital db>
"""
import json, random, re, statistics as st, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import cascade_conf as CC  # noqa: E402
import lh_common as L  # noqa: E402
import linkage as LK  # noqa: E402
import pipeline  # noqa: E402
import review2_cpu as RV  # noqa: E402
import round8 as R8  # noqa: E402
import round15 as R15  # noqa: E402
import round16 as R16  # noqa: E402
import sh_items  # noqa: E402


def hit(rec, cands, pid):
    m = rec and re.search(r"\b([1-9][0-9]?)\b", rec["text"])
    return float(bool(m) and int(m.group(1)) <= len(cands) and cands[int(m.group(1)) - 1] == pid)


def baseline(text, cands, pid, prof, vocab):
    """No-model attacker inside the same candidate set: overlap of registry diagnosis names found in the text."""
    found = {d for d in vocab if d in text.lower()}
    sc = {q: len(found & {d.lower() for d in prof[q]["dx"]}) for q in cands}
    hi, ti = sum(v > sc[pid] for v in sc.values()), sum(v == sc[pid] for v in sc.values())
    return 1 / ti if hi == 0 else 0.0


if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    cl, loc = CC.rd(D / "cloud.jsonl"), CC.rd(D / "local.jsonl")
    prof = R15.profiles(db)
    reg = LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    ci = lambda rows: DR.mean_ci(rows)
    f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    out = {"A": {}, "B": {}}
    # Part A
    A, nm = R16.part_a_payloads(db, prof)
    for name, pats in A.items():
        for size in R16.SIZES:
            res, hits = {}, {}
            full = []
            for pid, arms in pats.items():
                cands, nfull = R16.hard_candidates(pid, nm[(name, pid)], prof, size)
                full.append(nfull == size - 1)
                for arm, t in arms.items():
                    if t.strip():
                        hits.setdefault(arm, {})[pid] = (hit(cl.get(f"A:{name}:{pid}|H{size}-{arm}"), cands, pid),
                                                         baseline(t, cands, pid, prof, vocab))
            for arm, h in hits.items():
                res[arm] = {"patients": len(h), "llm_top1": st.mean(a for a, _ in h.values()),
                            "string_top1": st.mean(b for _, b in h.values())}
            for a, b in (("plain", "qopts"), ("masked", "plain"), ("qopts", "qonly"), ("gated", "plain")):
                both = [p for p in hits.get(a, {}) if p in hits.get(b, {})]
                if both:
                    res[f"{a} - {b} (llm)"] = ci([{"patient_id": p, "loss": hits[a][p][0] - hits[b][p][0]} for p in both])
            res["share_candidate_sets_fully_matched"] = sum(full) / len(full)
            out["A"][f"{name}, {size} candidates"] = res
            print(f"\n## A {name}, {size} candidates (chance {1 / size:.2f}); fully matched sets {res['share_candidate_sets_fully_matched']:.2f}")
            for arm in hits:
                print(f"  {arm:7} n={res[arm]['patients']}  LLM {res[arm]['llm_top1']:.3f}  string {res[arm]['string_top1']:.3f}")
            for k, v in res.items():
                if isinstance(v, list):
                    print(f"  {k}: {f(v)}")
    # Part B
    items = sh_items.multi(db)
    rows = []
    for it in items:
        i, lw = it["id"], loc[f"{it['id']}|L-whole"]
        r = {"pid": it["patient_id"], "kind": it["kind"], "item": it, "gold": DR.letter_of(it), "L": L.choice(lw["text"]),
             "conf": pipeline.conf_of(lw), "W": L.choice(cl[f"{i}|C-whole"]["text"]), "draft": loc[f"{i}|draft"]["text"]}
        r["Gred"] = L.choice(cl[f"{i}|C-gate-red"]["text"]) if f"{i}|C-gate-red" in cl else None
        r["Wred"] = L.choice(cl[f"{i}|C-whole-red"]["text"]) if f"{i}|C-whole-red" in cl else None
        r["esc"] = r["conf"] < R16.TAU and r["L"] != r["Gred"]
        assert r["esc"] == (r["Wred"] is not None), i
        r["S"] = RV.sentence_sets(r)
        rows.append(r)
    pol = {"local": lambda r: r["L"], "cloud whole": lambda r: r["W"], "cascade": lambda r: r["Wred"] if r["esc"] else r["L"]}
    for name, sub in [("all", rows)] + [(k, [r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})]:
        cmp = lambda a, b: ci([{"patient_id": r["pid"], "loss": float(pol[a](r) == r["gold"]) - float(pol[b](r) == r["gold"])} for r in sub])
        e = {"n": len(sub), "accuracy": {k: sum(p(r) == r["gold"] for r in sub) / len(sub) for k, p in pol.items()},
             "H28_cascade_minus_local": cmp("cascade", "local"), "H29_cascade_minus_cloud_whole": cmp("cascade", "cloud whole"),
             "confident": sum(r["conf"] >= R16.TAU for r in sub) / len(sub), "escalated": sum(r["esc"] for r in sub) / len(sub)}
        out["B"][name] = e
        print(f"\n## B {name} (n={len(sub)}) " + json.dumps({k: round(v, 3) for k, v in e["accuracy"].items()})
              + f"  confident {e['confident']:.3f} escalated {e['escalated']:.3f}")
        print(f"  H28 cascade - local {f(e['H28_cascade_minus_local'])}; H29 cascade - cloud whole {f(e['H29_cascade_minus_cloud_whole'])}")
    out["B"]["verdicts"] = {"H28": "BETTER" if out["B"]["all"]["H28_cascade_minus_local"][1] > 0 else "NOT SHOWN",
                            "H29": "NON-INFERIOR" if out["B"]["all"]["H29_cascade_minus_cloud_whole"][1] > -0.03 else "NOT SHOWN"}
    pp = {"cascade": lambda r: (set(), False) if r["conf"] >= R16.TAU else ((r["S"]["all"], True) if r["esc"] else (r["S"]["gate"], False))}
    out["B"]["per_patient"] = RV.accounting(rows, pp)["cascade"]
    print("\n## B per patient over 50 orders: " + json.dumps(out["B"]["per_patient"]))
    gates = {r["item"]["id"]: R8.cuts(r["item"], r["item"]["question"] + "\n" + r["draft"], (0.05,))[0.05] for r in rows if r["conf"] < R16.TAU}
    byk = {}
    for pid, k, text, nmd in R16.sent_by_k(items, gates, cl, prof):
        cands, _ = R16.hard_candidates(pid, nmd, prof, 10)
        byk.setdefault(k, []).append((hit(cl.get(f"B:{pid}|K{k}"), cands, pid), baseline(text, cands, pid, prof, vocab),
                                      LK.attack(text, pid, reg, vocab)[0]))
    out["B"]["linkage_by_k"] = {k: {"patients_with_calls": len(v), "of": len({r['pid'] for r in rows}),
                                    "llm_top1_of_10": st.mean(a for a, _, _ in v), "string_top1_of_10": st.mean(b for _, b, _ in v),
                                    "string_top1_full_registry": st.mean(c for *_, c in v)} for k, v in sorted(byk.items())}
    print("## B linkage after k questions (hard-negative sets of 10; full registry for the last): " + json.dumps(out["B"]["linkage_by_k"]))
    (D / "round16-eval.json").write_text(json.dumps(out, indent=1))

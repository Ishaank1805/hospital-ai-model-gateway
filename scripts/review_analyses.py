"""CPU analyses requested by the blind review (REVIEW.md, F2, M3, M4, M5, M6), from committed outputs only.

  python scripts/review_analyses.py <synthetic hospital db>

Writes reports/disclosure-gateway/data/review-analyses.json and k-curve.csv, and prints markdown tables:
  (a) cumulative per-patient disclosure against question index k
  (b) identifiers and diagnoses reaching the cloud per patient, counting payload AND question/option text
  (c) bounded-policy accuracy under per-patient budgets 10-90%
  (d) Synthetic Hospital per question type, with the string-match baseline
  (e) patient-level sign-flip permutation p-values and Holm adjustment
  (f) unparsed answers
"""
import json, random, re, sys
from collections import defaultdict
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

R = ROOT / "reports/draft-retrieval"
OUT = ROOT / "reports/disclosure-gateway/data"
TAU = 0.95
rd = CC.rd


def load_sets(db):
    bench = L.load_benchmark(DR.DATA)
    sets = {}
    lh0 = L.build_items(bench, ("T1",))
    sets["LongHealth order 0"] = (lh0, rd(R / "round3/local-whole.jsonl"), rd(R / "round3/cloud.jsonl"), rd(R / "main/cloud.jsonl"),
                                  rd(R / "round3/drafts.jsonl"), rd(R / "round5/conf.jsonl"), rd(R / "round8/cloud.jsonl"))
    for k in (1, 2):
        D = R / f"round11/order{k}"; c = rd(D / "cloud.jsonl")
        sets[f"LongHealth order {k}"] = (L.build_items(bench, ("T1",), L.SEED + k), rd(D / "local-whole.jsonl"), c, c, rd(D / "drafts.jsonl"),
                                         rd(D / "local-whole.jsonl"), c)
    c6 = rd(R / "round6/cloud.jsonl")
    sets["Synthetic Hospital round 6"] = (sh_items.build(db, splits=("train",))[0], rd(R / "round6/local-whole.jsonl"), c6, c6,
                                          rd(R / "round6/drafts.jsonl"), rd(R / "round6/local-whole.jsonl"), rd(R / "round8/cloud.jsonl"))
    used = {it["patient_id"] for it in sets["Synthetic Hospital round 6"][0]}
    c10 = rd(R / "round10/cloud.jsonl")
    sets["Synthetic Hospital round 10"] = (sh_items.build(db, splits=("train",), seed=sh_items.SEED + 1, exclude=used)[0],
                                           rd(R / "round10/local-whole.jsonl"), c10, c10, rd(R / "round10/drafts.jsonl"),
                                           rd(R / "round10/local-whole.jsonl"), c10)
    return bench, sets


def build_rows(items, loc, cl, wh, dr, conf, new):
    rows = PP.prepare(items, loc, cl, wh, dr, conf, (0.05,))
    E.add_contrast(rows, items, new, dr)
    for r, it in zip(rows, items):
        r["item"] = it
    return rows


POLICIES = {
    "local only": lambda r: (r["L"], set(), False),
    "cloud reads everything": lambda r: (r["W"], r["all"], True),
    "whole-record fallback": lambda r: (r["L"], set(), False) if r["conf"] >= TAU else
        ((r["L"], r["cut"][0.05], True) if r["L"] == r["C"][0.05] else (r["W"], r["all"], True)),
    "bounded (contrast 20%)": lambda r: (r["L"], set(), False) if r["conf"] >= TAU else
        ((r["L"], r["cut"][0.05], True) if r["L"] == r["C"][0.05] else (r["C"]["con0.2"], r["cut"][0.05] | r["cut"]["con0.2"], True)),
}


def birthday_forms(b):
    import calendar
    if "/" in b[:10]:  # the benchmark stores some birthdays as MM/DD/YYYY, others as YYYY-MM-DD
        m, d, y = b[:10].split("/")
    else:
        y, m, d = b[:10].split("-")
    return {f"{d}.{m}.{y}", f"{m}/{d}/{y}", f"{y}-{m}-{d}", f"{calendar.month_name[int(m)]} {int(d)}, {y}"}


def per_patient(rows, policy, bench=None):
    """Cumulative state per patient in question order; returns per-patient dicts and the k-curve."""
    state = defaultdict(lambda: {"sent": set(), "text": [], "k": 0})
    curve = defaultdict(list)
    for r in rows:
        ans, sent, called = policy(r)
        s = state[r["pid"]]; s["k"] += 1; s["sent"] |= sent
        if called:
            s["text"].append(r["item"]["question"] + "\n" + r["item"]["options"])
        curve[s["k"]].append(len(s["sent"]) / len(r["all"]))
        s["all"] = r["all"]; s["item"] = r["item"]
    out = {}
    for pid, s in state.items():
        sent_text = "\n".join(sorted(s["sent"])) + "\n" + "\n".join(s["text"])
        rec = {"share": len(s["sent"]) / len(s["all"]), "whole": len(s["sent"]) >= len(s["all"]), "qo_calls": len(s["text"])}
        if bench is not None:  # LongHealth: the record names the patient, gives the birth date and the main diagnosis
            p = bench[pid]
            rec["surname"] = p["name"].split()[-1] in sent_text
            rec["birthdate"] = any(f in sent_text for f in birthday_forms(p["birthday"]))
            rec["diagnosis"] = p["diagnosis"].lower() in sent_text.lower()
        out[pid] = rec
    return out, {k: sum(v) / len(v) for k, v in sorted(curve.items())}


def sh_facts(rows, policy, db):
    """Share of each patient's gold active diagnoses whose names reach the cloud (payload, question or options)."""
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    gold = {str(p): [a["display_name"].lower() for a in json.loads(g)["active_diagnoses"]]
            for p, g in con.execute("select patient_id, ground_truth from benchmark_ground_truth where task='patient_diagnosis'")}
    text = defaultdict(list)
    for r in rows:
        _, sent, called = policy(r)
        if called:
            text[r["pid"]] += list(sent) + [r["item"]["question"], r["item"]["options"]]
    shares = []
    for pid in {r["pid"] for r in rows}:
        t = "\n".join(text.get(pid, [])).lower(); names = gold.get(pid, [])
        shares.append(sum(n in t for n in names) / len(names) if names else 0.0)
    return sum(shares) / len(shares)


def budgets(rows):
    out = {}
    for b in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, None):
        v = PP.replay(rows, "con0.2", b)
        out["none" if b is None else f"{b:.0%}"] = {"accuracy": v["accuracy"], "patient_share_mean": v["patient_share_mean"]}
    return out


def signflip(diffs_by_patient, n=20000, seed=20261120):
    """Two-sided p-value of the mean per-patient difference under random sign flips of whole patients."""
    d = [sum(v) for v in diffs_by_patient.values()]
    obs = abs(sum(d)); rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def diffs(rows, f, g):
    out = defaultdict(list)
    for r in rows:
        out[r["pid"]].append(float(f(r)[0] == r["gold"]) - float(g(r)[0] == r["gold"]))
    return out


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k]); m = len(ps); adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k])); adj[k] = running
    return adj


if __name__ == "__main__":
    db = sys.argv[1]
    bench, sets = load_sets(db)
    res, curves = {}, {}
    for name, args in sets.items():
        rows = build_rows(*args)
        lh = name.startswith("LongHealth")
        entry = {"n": len(rows), "patients": len({r["pid"] for r in rows}), "policies": {}}
        for pname, pol in POLICIES.items():
            pp, curve = per_patient(rows, pol, bench if lh else None)
            v = list(pp.values())
            d = {"accuracy": sum(pol(r)[0] == r["gold"] for r in rows) / len(rows),
                 "unparsed": sum(pol(r)[0] is None for r in rows),
                 "patient_share_mean": sum(x["share"] for x in v) / len(v),
                 "patients_whole": sum(x["whole"] for x in v) / len(v),
                 "questions_with_cloud_call": sum(pol(r)[2] for r in rows) / len(rows)}
            if lh:
                d |= {k: sum(x[k] for x in v) / len(v) for k in ("surname", "birthdate", "diagnosis")}
            else:
                d["gold_diagnoses_disclosed"] = sh_facts(rows, pol, db)
            entry["policies"][pname] = d
            if lh:
                curves[(name, pname)] = curve
        entry["budgets"] = budgets(rows)
        b, lo = POLICIES["bounded (contrast 20%)"], POLICIES["local only"]
        entry["signflip_p"] = {"bounded vs local": signflip(diffs(rows, b, lo)),
                               "bounded vs cloud": signflip(diffs(rows, b, POLICIES["cloud reads everything"]))}
        if not lh:  # per question type and the string-match baseline (distractors never appear in the record text)
            def match(r):
                opts = dict(re.findall(r"^([A-F]): (.*)$", r["item"]["options"], re.M))
                hit = [l for l, t in opts.items() if t.lower() in r["item"]["documents"].lower()]
                return hit[0] if len(hit) == 1 else None
            entry["by_type"] = {}
            for kind in ("presence", "date"):
                sub = [r for r in rows if r["item"]["kind"] == kind]
                acc = lambda f: sum(f(r) == r["gold"] for r in sub) / len(sub)
                entry["by_type"][kind] = {"n": len(sub), "local": acc(lambda r: r["L"]), "string match (abstain = wrong)": acc(match),
                                          "string match else local": acc(lambda r: match(r) or r["L"]),
                                          "bounded": acc(lambda r: b(r)[0]), "whole-record fallback": acc(lambda r: POLICIES["whole-record fallback"](r)[0]),
                                          "cloud reads everything": acc(lambda r: r["W"])}
        res[name] = entry
    # (e) Holm over the bounded-policy family reported as results (H15 and H16 confirmatory; order 0 exploratory)
    fam = {f"{k}: bounded vs local": v["signflip_p"]["bounded vs local"] for k, v in res.items()}
    res["holm_bounded_vs_local"] = {"raw": fam, "adjusted": holm(fam)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review-analyses.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "k-curve.csv", "w") as f:
        f.write("dataset,policy,k,mean_patient_share\n")
        for (n, p), c in curves.items():
            for k, v in c.items():
                f.write(f"{n},{p},{k},{v:.4f}\n")
    for name, e in res.items():
        if name.startswith("holm"):
            continue
        print(f"\n## {name} (n={e['n']}, patients={e['patients']}); sign-flip p: " + json.dumps({k: round(v, 4) for k, v in e["signflip_p"].items()}))
        for p, d in e["policies"].items():
            print("  " + p + ": " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()))
        print("  budgets: " + ", ".join(f"{k}: {v['accuracy']:.3f}@{v['patient_share_mean']:.0%}" for k, v in e["budgets"].items()))
        for kind, d in e.get("by_type", {}).items():
            print(f"  {kind}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()))
    print("\nHolm (bounded vs local): " + json.dumps({k: round(v, 4) for k, v in res["holm_bounded_vs_local"]["adjusted"].items()}))
    lh_curve = {k: round(v, 3) for k, v in curves[("LongHealth order 0", "bounded (contrast 20%)")].items()}
    print("k-curve, LongHealth order 0, bounded:", lh_curve)

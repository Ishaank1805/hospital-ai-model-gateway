"""Round 12 evaluation (docs/prereg_draft_retrieval.md, "Round 12").

  python scripts/round12_eval.py <round-12 output dir> <synthetic hospital db>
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
import review_analyses as RA  # noqa: E402
import round12 as R12  # noqa: E402

TAU = 0.95

if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    new = CC.rd(D / "cloud.jsonl")
    bench, sets = RA.load_sets(db)
    out = {}
    for name, key in (("LongHealth order 0", "LH0"), ("Synthetic Hospital round 10", "SH10")):
        rows = RA.build_rows(*sets[name])
        ch = lambda k: L.choice(new[k]["text"]) if k in new else None
        for r in rows:
            i = r["item"]["id"]
            r["Wred"], r["Gred"] = ch(f"{i}|C-whole-red"), ch(f"{i}|C-gate-red")
            r["Cred"], r["Cfree"] = ch(f"{i}|C-con-red"), ch(f"{i}|C-cfree@0.2")
        pol = {
            "local": lambda r: r["L"],
            "cloud whole": lambda r: r["W"],
            "cloud whole, de-identified": lambda r: r["Wred"],
            "bounded (options contrast)": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == r["C"][0.05] else r["C"]["con0.2"],
            "bounded (option-free contrast)": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == r["C"][0.05] else r["Cfree"],
            "bounded, redacted": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == r["Gred"] else r["Cred"],
        }
        acc = {k: sum(f(r) == r["gold"] for r in rows) / len(rows) for k, f in pol.items()}
        cmp = lambda a, b: DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol[a](r) == r["gold"]) - float(pol[b](r) == r["gold"])} for r in rows])
        e = {"accuracy": acc,
             "H18_deid_whole_minus_whole": cmp("cloud whole, de-identified", "cloud whole"),
             "H17_optionfree_minus_options": cmp("bounded (option-free contrast)", "bounded (options contrast)"),
             "optionfree_minus_local": cmp("bounded (option-free contrast)", "local"),
             "H19_redacted_bounded_minus_local": cmp("bounded, redacted", "local"),
             "redacted_bounded_minus_bounded": cmp("bounded, redacted", "bounded (options contrast)")}
        if key == "LH0":  # leftover known identifiers in what the redacted bounded policy sends (payload + question + options)
            leak = defaultdict(lambda: {"surname": False, "dob": False})
            for r in rows:
                if r["conf"] >= TAU:
                    continue
                it = r["item"]; red = R12.redactor(it, bench[it["patient_id"]])
                parts = [red(it["question"]), red(it["options"]), red("\n".join(r["cut"][0.05]))]
                if r["L"] != r["Gred"]:
                    parts.append(red("\n".join(r["cut"].get("con0.2", set()))))
                t = "\n".join(parts); p = bench[it["patient_id"]]
                leak[it["patient_id"]]["surname"] |= p["name"].split()[-1] in t
                leak[it["patient_id"]]["dob"] |= any(f in t for f in RA.birthday_forms(p["birthday"]))
            e["redacted_patients_with_surname"] = sum(v["surname"] for v in leak.values()) / 20
            e["redacted_patients_with_dob"] = sum(v["dob"] for v in leak.values()) / 20
        out[name] = e
        f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
        print(f"\n## {name}\n" + json.dumps({k: round(v, 3) for k, v in acc.items()}))
        for k, v in e.items():
            if k != "accuracy":
                print(f"  {k}: {f(v) if isinstance(v, list) else v}")
    (D / "round12-eval.json").write_text(json.dumps(out, indent=1))

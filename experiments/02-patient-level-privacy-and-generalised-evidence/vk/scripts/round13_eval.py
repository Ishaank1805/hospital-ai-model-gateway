"""Round 13 evaluation (docs/prereg_draft_retrieval.md, "Round 13").

  python scripts/round13_eval.py <round-13 output dir> <synthetic hospital db>
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import lh_common as L  # noqa: E402
import pipeline as P  # noqa: E402
import round8 as R8  # noqa: E402
import sh_items  # noqa: E402
import cascade_conf as CC  # noqa: E402

TAU = 0.95
POL = {
    "local": lambda r: r["L"],
    "local closed-book": lambda r: r["closed"],
    "cloud whole": lambda r: r["W"],
    "cloud whole, de-identified": lambda r: r["Wred"],
    "cascade, de-identified fallback": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == r["Gred"] else r["Wred"],
}

def build_rows(D, db):
    """One row per item; r["gate"] is the unredacted 5% cut, r["item"] the item."""
    loc, cl = CC.rd(D / "local.jsonl"), CC.rd(D / "cloud.jsonl")
    rows = []
    for it in sh_items.complaints(db):
        i, lw = it["id"], loc[f"{it['id']}|L-whole"]
        r = {"pid": it["patient_id"], "kind": it["kind"], "gold": DR.letter_of(it), "L": L.choice(lw["text"]), "conf": P.conf_of(lw),
             "closed": L.choice(loc[f"{i}|L-closed"]["text"]), "W": L.choice(cl[f"{i}|C-whole"]["text"]),
             "Wred": L.choice(cl[f"{i}|C-whole-red"]["text"]), "Gred": L.choice(cl[f"{i}|C-gate-red"]["text"])}
        gate = R8.cuts(it, it["question"] + "\n" + loc[f"{i}|draft"]["text"], (0.05,))[0.05]
        r["sent"] = 0.0 if r["conf"] >= TAU else 1.0 if r["L"] != r["Gred"] else len(gate.split()) / len(it["documents"].split())
        r["gate"], r["item"] = gate, it
        rows.append(r)
    return rows


if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    rows = build_rows(D, db)
    out = {}
    for name, sub in (("all", rows), ("cc-date", [r for r in rows if r["kind"] == "cc-date"]), ("cc-dx", [r for r in rows if r["kind"] == "cc-dx"])):
        acc = {k: sum(f(r) == r["gold"] for r in sub) / len(sub) for k, f in POL.items()}
        cmp = lambda a, b: DR.mean_ci([{"patient_id": r["pid"], "loss": float(POL[a](r) == r["gold"]) - float(POL[b](r) == r["gold"])} for r in sub])
        e = {"n": len(sub), "accuracy": acc,
             "H20_cascade_minus_local": cmp("cascade, de-identified fallback", "local"),
             "H21_cascade_minus_cloud_whole": cmp("cascade, de-identified fallback", "cloud whole"),
             "H22_deid_whole_minus_whole": cmp("cloud whole, de-identified", "cloud whole"),
             "cascade_minus_closed_book": cmp("cascade, de-identified fallback", "local closed-book"),
             "confident_share": sum(r["conf"] >= TAU for r in sub) / len(sub),
             "escalated_share": sum(r["conf"] < TAU and r["L"] != r["Gred"] for r in sub) / len(sub),
             "mean_record_share_sent": sum(r["sent"] for r in sub) / len(sub)}
        if name == "all":
            e["verdicts"] = {"H20": "BETTER" if e["H20_cascade_minus_local"][1] > 0 else "NOT SHOWN",
                             "H21": "NON-INFERIOR" if e["H21_cascade_minus_cloud_whole"][1] > -0.03 else "NOT SHOWN",
                             "H22": "NON-INFERIOR" if e["H22_deid_whole_minus_whole"][1] > -0.03 else "NOT SHOWN"}
        out[name] = e
        f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
        print(f"\n## {name} (n={len(sub)})\n" + json.dumps({k: round(v, 3) for k, v in acc.items()}))
        for k, v in e.items():
            if k not in ("accuracy", "n"):
                print(f"  {k}: {f(v) if isinstance(v, list) else v}")
    (D / "round13-eval.json").write_text(json.dumps(out, indent=1))

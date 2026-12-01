"""Round 14 evaluation (docs/prereg_draft_retrieval.md, "Round 14").

  python scripts/round14_eval.py <round-14 output dir> <synthetic hospital db>
"""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import cascade_conf as CC  # noqa: E402
import lh_common as L  # noqa: E402
import linkage as LK  # noqa: E402
import round8 as R8  # noqa: E402
import round12 as R12  # noqa: E402
import round14 as R14  # noqa: E402

if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    new = CC.rd(D / "cloud.jsonl")
    reg = LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    out = {}
    for name, rows in R14.common_rows(db).items():
        fb = {"whole": lambda r: r["Wred"]}
        for s in (25, 50):
            fb[f"d{s}"] = lambda r, s=s: L.choice(new[f"{r['item']['id']}|C-d{s}-red"]["text"])
        pol = {"local": lambda r: r["L"], "cloud whole": lambda r: r["W"]}
        pol |= {f"cascade, {k} fallback": (lambda r, f=f: f(r) if R14.escalated(r) else r["L"]) for k, f in fb.items()}
        acc = {k: sum(f(r) == r["gold"] for r in rows) / len(rows) for k, f in pol.items()}
        cmp = lambda a, b: DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol[a](r) == r["gold"]) - float(pol[b](r) == r["gold"])} for r in rows])
        esc = [r for r in rows if R14.escalated(r)]
        e = {"n": len(rows), "escalated": len(esc), "accuracy": acc,
             "accuracy_on_escalated": {k: sum(f(r) == r["gold"] for r in esc) / len(esc) for k, f in fb.items()}}
        for k in ("d25", "d50"):
            e[f"{k}_minus_whole_fallback"] = cmp(f"cascade, {k} fallback", "cascade, whole fallback")
            e[f"{k}_minus_local"] = cmp(f"cascade, {k} fallback", "local")
            e[f"{k}_minus_cloud_whole"] = cmp(f"cascade, {k} fallback", "cloud whole")
        if name != "LH0":  # registry linkage; LongHealth has no registry
            link = {}
            for k in ("whole", "d25", "d50"):
                texts = defaultdict(str)
                for r in rows:
                    it = r["item"]; red = R12.redactor(it, None); texts[r["pid"]] += ""
                    if r["conf"] >= R14.TAU:
                        continue
                    texts[r["pid"]] += "\n" + red(it["question"] + "\n" + it["options"]) + "\n" + red(r["gate"])
                    if R14.escalated(r):
                        texts[r["pid"]] += "\n" + red(it["documents"] if k == "whole" else
                                                      R8.cuts(it, it["question"] + "\n" + r["draft"], (int(k[1:]) / 100,))[int(k[1:]) / 100])
                link[k] = LK.summarise(texts, reg, vocab)
            e["linkage"] = link
        out[name] = e
        f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
        print(f"\n## {name} (n={len(rows)}, escalated {len(esc)})\n" + json.dumps({k: round(v, 3) for k, v in acc.items()}))
        print("  on escalated: " + json.dumps({k: round(v, 3) for k, v in e["accuracy_on_escalated"].items()}))
        for k, v in e.items():
            if isinstance(v, list):
                print(f"  {k}: {f(v)}")
        for k, v in e.get("linkage", {}).items():
            print(f"  linkage, {k} fallback: top1 {v['expected_top1']:.3f}, top10 {v['share_top10']:.3f}")
    (D / "round14-eval.json").write_text(json.dumps(out, indent=1))

"""Round 15 evaluation (docs/prereg_draft_retrieval.md, "Round 15").

  python scripts/round15_eval.py <round-15 output dir> <synthetic hospital db>
"""
import json, re, sys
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

if __name__ == "__main__":
    D, db = Path(sys.argv[1]), sys.argv[2]
    new = CC.rd(D / "cloud.jsonl")
    prof = R15.profiles(db); mask = R15.masker(prof)
    reg = LK.registry(db); vocab = set().union(*(dx for *_, dx in reg.values()))
    out = {}
    f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    for name, rows in R14.common_rows(db).items():
        if name == "LH0":
            continue
        ch = lambda r, c: L.choice(new[f"{r['item']['id']}|{c}"]["text"])
        pol = {"local": lambda r: r["L"], "cloud whole": lambda r: r["W"],
               "cascade": lambda r: r["L"] if r["conf"] >= R14.TAU or r["L"] == r["Gred"] else r["Wred"],
               "cascade, masked": lambda r: r["L"] if r["conf"] >= R14.TAU or r["L"] == ch(r, "C-gate-mask") else ch(r, "C-whole-mask")}
        cmp = lambda a, b: DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol[a](r) == r["gold"]) - float(pol[b](r) == r["gold"])} for r in rows])
        e = {"accuracy": {k: sum(p(r) == r["gold"] for r in rows) / len(rows) for k, p in pol.items()},
             "H24_masked_minus_cascade": cmp("cascade, masked", "cascade"), "masked_minus_local": cmp("cascade, masked", "local"),
             "masked_minus_cloud_whole": cmp("cascade, masked", "cloud whole"),
             "escalated_masked": sum(r["conf"] < R14.TAU and r["L"] != ch(r, "C-gate-mask") for r in rows) / len(rows)}
        e["verdict_H24"] = "NON-INFERIOR" if e["H24_masked_minus_cascade"][1] > -0.03 else "NOT SHOWN"
        # LLM attack: share of patients (with any cloud call) whose entry the model picks among ten; chance 0.1
        hits = {}
        for kind in ("plain", "mask", "qonly"):
            for pid in sorted({r["pid"] for r in rows}):
                rec = new.get(f"{name}:{pid}|A-{kind}")
                if rec:
                    m = re.search(r"\b(10|[1-9])\b", rec["text"])
                    hits.setdefault(kind, {})[pid] = float(bool(m) and R15.candidates(pid, prof)[int(m.group(1)) - 1] == pid)
        e["llm_attack_top1"] = {k: sum(v.values()) / len(v) for k, v in hits.items()}
        e["llm_attack_patients"] = len(hits["plain"])
        both = [p for p in hits["plain"] if p in hits["mask"]]
        e["H25_mask_minus_plain_attack"] = DR.mean_ci([{"patient_id": p, "loss": hits["mask"][p] - hits["plain"][p]} for p in both])
        # string attacker on the masked payloads (registry of 1,268; chance 0.0008)
        ma = {r["item"]["id"]: (ch(r, "C-gate-mask"), None) for r in rows if r["conf"] < R14.TAU}
        plain, msk, qonly = R15.payloads(rows, mask, ma)
        pids = {r["pid"] for r in rows}
        e["string_attack_top1"] = {k: LK.summarise({p: t.get(p, "") for p in pids}, reg, vocab)["expected_top1"]
                                   for k, t in (("plain", plain), ("mask", msk), ("qonly", qonly))}
        out[name] = e
        print(f"\n## {name}\n  accuracy " + json.dumps({k: round(v, 3) for k, v in e["accuracy"].items()}))
        for k in ("H24_masked_minus_cascade", "masked_minus_local", "masked_minus_cloud_whole", "H25_mask_minus_plain_attack"):
            print(f"  {k}: {f(e[k])}")
        print(f"  verdict H24 {e['verdict_H24']}; escalated (masked) {e['escalated_masked']:.3f}")
        print(f"  LLM attack top-1 over {e['llm_attack_patients']} patients (chance 0.1): " + json.dumps({k: round(v, 3) for k, v in e["llm_attack_top1"].items()}))
        print("  string attack top-1 over all patients: " + json.dumps({k: round(v, 3) for k, v in e["string_attack_top1"].items()}))
    (D / "round15-eval.json").write_text(json.dumps(out, indent=1))

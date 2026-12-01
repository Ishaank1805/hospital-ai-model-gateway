"""Round 7 evaluation (docs/prereg_draft_retrieval.md, "Round 7"): does per-patient date shifting of everything sent
to the cloud cost accuracy? Compares the same policies with shifted and unshifted cloud answers from one GPU.

  python scripts/round7_eval.py <round-7 output dir> <synthetic hospital db>
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import cascade_conf as CC  # noqa: E402
import draft_retrieval as DR  # noqa: E402
import lh_common as L  # noqa: E402
import sh_items  # noqa: E402

TAU, MARGIN = 0.95, -0.03
R = ROOT / "reports/draft-retrieval"

if __name__ == "__main__":
    D = Path(sys.argv[1]); cloud, conf = CC.rd(D / "cloud.jsonl"), CC.rd(R / "round5/conf.jsonl")
    sets = {"LongHealth": (L.build_items(L.load_benchmark(DR.DATA), tasks=("T1",)), "round3", CC.rd(R / "main/cloud.jsonl")),
            "SyntheticHospital": (sh_items.build(sys.argv[2])[0], "round4", None)}
    summary = {}
    for name, (items, rnd, ada_whole) in sets.items():
        local, drafts, ada = CC.rd(R / rnd / "local-whole.jsonl"), CC.rd(R / rnd / "drafts.jsonl"), CC.rd(R / rnd / "cloud.jsonl")
        ada_whole = ada_whole or ada
        rows = {}
        for v in ("", "-ds"):
            c = {f"{it['id']}|C-ctxd@0.05": cloud[f"{it['id']}|gate{v}"] for it in items} | \
                {f"{it['id']}|C-whole": cloud[f"{it['id']}|whole{v}"] for it in items}
            rows[v] = CC.rows_for(name, items, local, c, c, drafts, conf)
        res = {}
        for pol, tau in (("policy@0.95", TAU), ("cascade", 9), ("whole", 0.0)):
            f = (lambda r: (r["W"], 1.0)) if pol == "whole" else (lambda r, t=tau: CC.policy(r, t))
            acc = {v: sum(f(r)[0] == r["gold"] for r in rows[v]) / len(items) for v in rows}
            d = DR.mean_ci([{"patient_id": a["patient_id"], "loss": float(f(b)[0] == b["gold"]) - float(f(a)[0] == a["gold"])}
                            for a, b in zip(rows[""], rows["-ds"])])
            res[pol] = {"plain": acc[""], "shifted": acc["-ds"], "shifted_minus_plain": d}
        lt = lambda t: L.choice(t["text"])
        repro = {"whole": sum(lt(cloud[f"{it['id']}|whole"]) == lt(ada_whole[f"{it['id']}|C-whole"]) for it in items) / len(items),
                 "gate": sum(lt(cloud[f"{it['id']}|gate"]) == lt(ada[f"{it['id']}|C-ctxd@0.05"]) for it in items) / len(items)}
        h = res["policy@0.95"]["shifted_minus_plain"]
        summary[name] = {"policies": res, "same_letter_as_ada": repro,
                         "H12": {"diff_ci": h, "verdict": "NON-INFERIOR" if h[1] > MARGIN else "NOT SHOWN"}}
        print(f"{name}: " + "; ".join(f"{k} plain {v['plain']:.3f} shifted {v['shifted']:.3f} diff {v['shifted_minus_plain'][0]:+.4f} "
                                      f"[{v['shifted_minus_plain'][1]:+.4f}, {v['shifted_minus_plain'][2]:+.4f}]" for k, v in res.items()))
        print(f"   H12 {summary[name]['H12']['verdict']}; same letter as the Ada run: {repro}")
    (D / "round7-eval.json").write_text(json.dumps(summary, indent=1))

"""Round 19 evaluation (docs/prereg_draft_retrieval.md, "Round 19").

  python scripts/round19_eval.py <round-19 output dir> <synthetic hospital db>
"""
import json, statistics as st, sys
from collections import defaultdict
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
import round19 as R19  # noqa: E402

R = ROOT / "reports/draft-retrieval"
TAU = R19.TAU
f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"

def main(D, db, M=R19, ctag="llm", akey="L-sa-llm", src="M", out_name="round19-eval.json"):
    """M: the minimiser module (its sent_texts); ctag/akey/src: the keys of its cloud answers, attack and 2B outputs."""
    ans = CC.rd(D / "local.jsonl") | CC.rd(D / "cloud.jsonl")
    c17 = CC.rd(R / "round17/cloud.jsonl")
    prof = R15.profiles(db)
    reg = LK.registry(db); vocab = set().union(*(dx for *_, dx in reg.values()))
    out = {}
    for name, rows in ((k, v) for k, v in R14.common_rows(db).items() if k != "LH0"):
        ch = lambda r, c: L.choice(ans[f"{r['item']['id']}|{c}"]["text"])
        pol = {"local": lambda r: r["L"],
               "cascade": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == r["Gred"] else r["Wred"],
               "cascade, strong-masked (round 17)": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == L.choice(c17[f"{r['item']['id']}|C-gate-smask"]["text"])
                   else L.choice(c17[f"{r['item']['id']}|C-whole-smask"]["text"]),
               "cascade, LLM-minimised": lambda r: r["L"] if r["conf"] >= TAU or r["L"] == ch(r, f"C-gate-{ctag}") else ch(r, f"C-whole-{ctag}")}
        cmp = lambda a, b: DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol[a](r) == r["gold"]) - float(pol[b](r) == r["gold"])} for r in rows])
        e = {"accuracy": {k: sum(p(r) == r["gold"] for r in rows) / len(rows) for k, p in pol.items()},
             "H35_llm_minus_cascade": cmp("cascade, LLM-minimised", "cascade"),
             "llm_minus_local": cmp("cascade, LLM-minimised", "local"),
             "escalated_llm": sum(r["conf"] < TAU and r["L"] != ch(r, f"C-gate-{ctag}") for r in rows) / len(rows)}
        # rewrite length relative to its input
        nonconf = [r for r in rows if r["conf"] < TAU]
        e["rewrite_words_share"] = {c: st.mean(len(ans[f"{r['item']['id']}|{src}-{c}"]["text"].split()) /
                                               max(1, len((r["gate"] if c == "gate" else r["item"]["documents"]).split())) for r in nonconf)
                                    for c in ("gate", "whole")}
        texts = M.sent_texts(rows, ans)
        nm = defaultdict(set)
        for r in rows:
            nm[r["pid"]] |= R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof)
        h, base, ref_plain, ref_strong = {}, {}, {}, {}
        for pid, t in texts.items():
            if not t.strip():
                continue
            cands = R17.sa_candidates(pid, nm[pid], prof, 10)
            h[pid] = E16.hit(ans.get(f"{name}:{pid}|{akey}"), cands, pid)
            base[pid] = E16.baseline(t, cands, pid, prof, vocab)
            ref_plain[pid] = E16.hit(c17.get(f"{name}:{pid}|S-sa-plain"), cands, pid)
            ref_strong[pid] = E16.hit(c17.get(f"{name}:{pid}|S-sa-strongmask"), cands, pid)
        e["attack_sa_top1"] = {"patients": len(h), "LLM-minimised": st.mean(h.values()), "string baseline": st.mean(base.values()),
                               "plain (round 17)": st.mean(ref_plain.values()), "strong-masked (round 17)": st.mean(ref_strong.values())}
        e["H36_llm_minus_plain"] = DR.mean_ci([{"patient_id": p, "loss": h[p] - ref_plain[p]} for p in h])
        e["llm_minus_strongmask"] = DR.mean_ci([{"patient_id": p, "loss": h[p] - ref_strong[p]} for p in h])
        e["verdicts"] = {"H35": "NON-INFERIOR" if e["H35_llm_minus_cascade"][1] > -0.03 else "NOT SHOWN",
                         "H36": "LOWERS" if e["H36_llm_minus_plain"][2] < 0 else "NOT SHOWN"}
        out[name] = e
        print(f"\n## {name}\n  accuracy " + json.dumps({k: round(v, 3) for k, v in e["accuracy"].items()}))
        print(f"  H35 LLM-minimised - cascade {f(e['H35_llm_minus_cascade'])}; vs local {f(e['llm_minus_local'])}; escalated {e['escalated_llm']:.3f}")
        print(f"  rewrite length / input: " + json.dumps({k: round(v, 3) for k, v in e["rewrite_words_share"].items()}))
        print(f"  attack (sa decoys, chance 0.10): " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in e["attack_sa_top1"].items()}))
        print(f"  H36 LLM-minimised - plain {f(e['H36_llm_minus_plain'])}; - strong-masked {f(e['llm_minus_strongmask'])}; {e['verdicts']}")
    (D / out_name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])

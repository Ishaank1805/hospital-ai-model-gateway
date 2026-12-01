"""Router bench (CPU, existing answers): which questions should go to the cloud's de-identified whole record?

Routers on LongHealth order 0, the round-10 Synthetic Hospital set and round 13 (round14.common_rows):
  cascade      current policy: escalate if local confidence < 0.95 and local != cloud on the redacted 5% cut
               (the 5% excerpt call is itself a disclosure)
  confidence   escalate if local confidence < 0.95, no excerpt call
  oracle       escalate iff the local answer is wrong and the de-identified whole-record answer is right
               (needs the de-identified answer for every item: available for round 12 sets and round 13)
  external     a predictor file: JSON {item id: 1 to escalate, 0 to keep local}, e.g. an interpretability probe
               (pass with --external <file>; items missing from it are kept local)
Per router: accuracy, escalations, excerpt calls, and per-patient exposure over 50 seeded question orders
(scripts/review2_cpu.accounting): share of patients whose whole record is sent, median question of the first send,
share of the record sent after 5 and 10 questions.

  python scripts/router_bench.py <synthetic hospital db> [--external preds.json]
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import review2_cpu as RV  # noqa: E402
import round14 as R14  # noqa: E402

TAU = R14.TAU


def routers(external):
    return {
        "cascade": lambda r: (r["conf"] < TAU and r["L"] != r["Gred"], r["conf"] < TAU),
        "confidence": lambda r: (r["conf"] < TAU, False),
        "oracle": lambda r: (r["L"] != r["gold"] and r["Wred"] == r["gold"], False),
        **({"external": lambda r: (bool(external.get(r["item"]["id"], 0)), False)} if external else {}),
    }  # each returns (escalate to the de-identified whole record?, excerpt call made?)


if __name__ == "__main__":
    db = sys.argv[1]
    external = json.loads(Path(sys.argv[sys.argv.index("--external") + 1]).read_text()) if "--external" in sys.argv else None
    out = {}
    for name, rows in R14.common_rows(db).items():
        for r in rows:
            r["S"] = RV.sentence_sets(r)
        res = {}
        for rn, f in routers(external).items():
            dec = [f(r) for r in rows]
            acc = sum((r["Wred"] if e else r["L"]) == r["gold"] for r, (e, _) in zip(rows, dec)) / len(rows)
            base = DR.mean_ci([{"patient_id": r["pid"], "loss": float((r["Wred"] if e else r["L"]) == r["gold"]) - float(r["L"] == r["gold"])}
                               for r, (e, _) in zip(rows, dec)])
            sent = {r["item"]["id"]: ((r["S"]["all"], True) if e else (r["S"]["gate"], False) if x else (set(), False))
                    for r, (e, x) in zip(rows, dec)}
            pp = RV.accounting(rows, {rn: lambda r: sent[r["item"]["id"]]})[rn]
            res[rn] = {"accuracy": acc, "minus_local": base, "escalations": sum(e for e, _ in dec),
                       "excerpt_calls": sum(x for _, x in dec), **{k: pp.get(k) for k in
                       ("patients_whole_record_sent", "median_first_whole_k", "share_after_5", "share_after_10", "share_final")}}
            v = res[rn]
            print(f"{name:5} {rn:10} acc {acc:.3f} ({base[0]:+.3f} vs local)  escalations {v['escalations']:3}  excerpt calls "
                  f"{v['excerpt_calls']:3}  whole record sent to {v['patients_whole_record_sent']:.0%} of patients, first at k="
                  f"{v['median_first_whole_k']}", flush=True)
        out[name] = res
    (ROOT / "reports/draft-retrieval/router-bench.json").write_text(json.dumps(out, indent=1))

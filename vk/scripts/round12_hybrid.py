import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"ported/ishaan_7077e6e")); sys.path.insert(0, str(ROOT/"scripts"))
import cascade_conf as CC, draft_retrieval as DR, lh_common as L, review_analyses as RA
new = CC.rd(ROOT/"reports/draft-retrieval/round12/cloud.jsonl"); bench, sets = RA.load_sets(sys.argv[1])
for name in ("LongHealth order 0", "Synthetic Hospital round 10"):
    rows = RA.build_rows(*sets[name])
    for r in rows:
        i = r["item"]["id"]; r["Wred"] = L.choice(new[f"{i}|C-whole-red"]["text"]); r["Gred"] = L.choice(new[f"{i}|C-gate-red"]["text"])
    pol = lambda r: r["L"] if r["conf"] >= 0.95 or r["L"] == r["Gred"] else r["Wred"]
    for ref, g in (("local", lambda r: r["L"]), ("cloud whole", lambda r: r["W"])):
        d = DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol(r) == r["gold"]) - float(g(r) == r["gold"])} for r in rows])
        print(f"{name}: redacted cascade with de-identified whole-record fallback acc {sum(pol(r)==r['gold'] for r in rows)/len(rows):.3f}; vs {ref} {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
    esc = sum(r["conf"] < 0.95 and r["L"] != r["Gred"] for r in rows)
    print(f"   escalated to de-identified whole record: {esc}/{len(rows)}")

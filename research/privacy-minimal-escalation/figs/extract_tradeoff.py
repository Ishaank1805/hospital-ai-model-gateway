"""Extract the measured points for figs/tradeoff.py from the run logs. Regenerate: python figs/extract_tradeoff.py"""
import csv, json
from pathlib import Path

LOGS = Path.home() / ".local/share/openresearch/run-logs"
SWEEP, LO, HYB, ATT, R25, R26 = ("6c304ce2-ad42-4957-b559-6bba48578390", "0fe4c89d-ebb6-4179-88ab-0e74b93a299f",
                                  "212fed7d-8b2d-47a4-81f1-1b40474dd145", "8f5c4bb9-5a1a-4440-8bba-c682b8d81fa7",
                                  "81086969-2712-4889-8e6d-fa0956d37938", "3657824a-cf56-4354-9242-73a1ebc53669")


def rows(run):
    return [json.loads(l) for l in (LOGS / f"{run}.log").read_text().splitlines() if l.startswith("{")]


acc = {r["arm"]: r["accuracy"] for r in rows(SWEEP) if r.get("kind") == "utility" and r["dataset"] == "SH"}
acc |= {r["arm"]: r["accuracy"] for r in rows(R25) if r.get("kind") == "utility" and r["dataset"] == "SH"}
acc["hybrid"] = next(r["accuracy"] for r in rows(HYB) if r.get("arm") == "hybrid" and r.get("dataset") == "SH")
coll = {"fallback": next(r["attack_accuracy"] for r in rows(ATT) if r.get("policy") == "fallback")}
coll |= {r["policy"].replace("lookup_only_", "lo_"): r["attack_accuracy"] for r in rows(SWEEP) if r.get("kind") == "leak_profile"}
coll |= {r["attack_policy"].replace("lookup_only_", "lo_"): r["attack_accuracy"] for r in rows(LO) if r.get("attack_policy", "").startswith("lookup_only")}
coll |= {r["policy"]: r["attack_accuracy"] for r in rows(R25) if r.get("kind") == "collateral"}
coll["hybrid"] = next(r["attack_accuracy"] for r in rows(HYB) if r.get("attack_policy") == "hybrid")
reid = {r["payload"]: r["string_registry_top1"] for r in rows(R26) if r.get("set") == "weak-reader SH"}
names = {"fallback": ("fallback", "fallback"), "hybrid": ("hybrid", None),
         **{f"lo_{b}": (f"lo_{b}", f"look_{b}" if b in (800, 1600) else None) for b in (200, 400, 800, 1600)},
         **{f"lookgen_{b}": (f"lookgen_{b}", f"lookgen_{b}") for b in (800, 1600)}}
with open(Path(__file__).with_name("tradeoff.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["policy", "family", "budget", "sh_accuracy", "collateral", "registry_reid"])
    for p, (ak, rk) in names.items():
        fam = "current" if p == "fallback" else "hybrid" if p == "hybrid" else "generalised" if "gen" in p else "lookup"
        budget = p.rsplit("_", 1)[-1] if "_" in p else ""
        a = acc.get(ak) if ak in acc else acc.get(p.replace("lo_", "lo_"))
        w.writerow([p, fam, budget, f"{acc[ak]:.4f}", f"{coll[p]:.4f}", f"{reid[rk]:.4f}" if rk else ""])
print(open(Path(__file__).with_name("tradeoff.csv")).read())

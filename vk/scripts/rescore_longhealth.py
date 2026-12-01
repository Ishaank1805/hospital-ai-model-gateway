"""Rescore Ishaan's committed LongHealth answers by the letter the model chose (clarifications.md items 10, 11).

Reads answers from git (no checkout needed) and the pinned benchmark from data/external/longhealth/.
Writes reports/rescoring/longhealth-letter.json and prints markdown tables.
"""
import io, json, math, re, subprocess, sys, tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
import lh_common as L  # noqa: E402
import menu_common as M  # noqa: E402

REF = "origin/ishaan-exp/longhealth-frontier"
FRONTIER = "reports/longhealth_frontier/20261117T184346Z-35e8fbc-full"
DELEG = "reports/longhealth/20261116T153518Z-16a1049-full"
FAMILIES = {"qwen2.5": {"qwen2.5-0.5b": .5, "qwen2.5-1.5b": 1.5, "qwen2.5-3b": 3, "qwen2.5-7b": 7, "qwen2.5-14b-awq": 14, "qwen2.5-32b-awq": 32},
            "llama3": {"llama3.2-1b": 1.2, "llama3.2-3b": 3.2, "llama3.1-8b": 8},
            "gemma3": {"gemma3-1b": 1, "gemma3-4b": 4.3, "gemma3-12b": 12.2}}
TINY = {"qwen2.5-0.5b", "llama3.2-1b", "gemma3-1b"}
BUDGETS = ["0.1", "0.2", "0.3", "0.5"]


def shards(path):
    """{relative dir: {id: text}} for every shard-*.jsonl under `path` at REF."""
    tar = tarfile.open(fileobj=io.BytesIO(subprocess.run(["git", "archive", REF, path], cwd=ROOT, capture_output=True, check=True).stdout))
    out = defaultdict(dict)
    for m in tar.getmembers():
        if re.search(r"shard-[^/]*\.jsonl$", m.name):
            for line in tar.extractfile(m).read().decode().splitlines():
                r = json.loads(line); out[str(Path(m.name).parent.relative_to(path))][r["id"]] = r["text"]
    return out


def letter_of(it):
    return next(l for l, t in re.findall(r"^([A-F]): (.*)$", it["options"], re.M) if t == it["correct"])


def ok(rule, ans, it):
    return L.correct(ans, it) if rule == "text" else L.choice(ans) == letter_of(it)


items = {it["id"]: it for it in L.build_items(L.load_benchmark(ROOT / "data/external/longhealth/benchmark_v5.json"))}
out = {"source_ref": subprocess.run(["git", "rev-parse", REF], cwd=ROOT, capture_output=True, text=True).stdout.strip()}

# 1. LongHealth delegation study: every stage that answers the MCQ, text vs letter rule.
deleg = shards(DELEG + "/stages")
rows = []
for key, ans in sorted(deleg.items()):
    if key.split("/")[0] in ("p4_plan", "p4_execute", "p3_rewrite"):
        continue
    for task in ("T1", "T3"):
        ids = [i for i in ans if i.startswith(task)]
        if ids:
            rows.append({"stage": key, "task": task, "n": len(ids),
                         **{r: sum(ok(r, ans[i], items[i]) for i in ids) / len(ids) for r in ("text", "letter")}})
out["delegation"] = rows
print("## LongHealth delegation study, text vs letter rule\n\n| Stage / reader | Task | n | Text | Letter |\n|---|---|---:|---:|---:|")
for r in rows:
    print(f"| {r['stage']} | {r['task']} | {r['n']} | {r['text']:.3f} | {r['letter']:.3f} |")

# 2. Frontier: accuracy per reader and budget, and the size slope of the mean loss, under both rules.
front = shards(FRONTIER + "/answers")
t1 = [it for it in items.values() if it["task"] == "T1"]
acc, slopes = {}, []
for rule in ("text", "letter"):
    per = {}
    for reader in [r for f in FAMILIES.values() for r in f]:
        a = front[reader]
        hit = {c: [ok(rule, a[f"{it['id']}|{c}|o0"], it) for it in t1] for c in ["whole", *BUDGETS]}
        acc[f"{rule}:{reader}"] = {c: sum(v) / len(v) for c, v in hit.items()}
        per[reader] = [{"patient_id": it["patient_id"], "loss": sum(hit["whole"][k] - hit[b][k] for b in BUDGETS) / len(BUDGETS)}
                       for k, it in enumerate(t1)]
    for fam, members in FAMILIES.items():
        for drop in (False, True):
            pres = {r: s for r, s in members.items() if not (drop and r in TINY)}
            c0 = sum(math.log2(s) for s in pres.values()) / len(pres)
            data = [{**x, "c": math.log2(s) - c0} for r, s in pres.items() for x in per[r]]
            fit = M.cluster_bootstrap_ols(data, lambda z: [1.0, z["c"]], 1, resamples=2000, seed=L.SEED)
            verdict = "HOLDS" if fit["ci_low"] > 0 else "REVERSED" if fit["ci_high"] < 0 else "NOT SHOWN"
            slopes.append({"rule": rule, "family": fam, "without_tiny": drop, "slope": fit["estimate"],
                           "ci": [fit["ci_low"], fit["ci_high"]], "verdict": verdict})
out["frontier_accuracy"], out["frontier_slopes"] = acc, slopes
print("\n## Frontier accuracy (text / letter)\n\n| Reader | " + " | ".join(["whole", *BUDGETS]) + " |\n|---|" + "---:|" * 5)
for reader in [r for f in FAMILIES.values() for r in f]:
    print(f"| {reader} | " + " | ".join(f"{acc['text:' + reader][c]:.3f} / {acc['letter:' + reader][c]:.3f}" for c in ["whole", *BUDGETS]) + " |")
print("\n## Size slope of the mean loss (10-50% cuts), per doubling\n\n| Rule | Family | Tiny readers dropped | Slope (95% CI) | Verdict |\n|---|---|---|---|---|")
for s in slopes:
    print(f"| {s['rule']} | {s['family']} | {s['without_tiny']} | {s['slope']:+.4f} ({s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}) | {s['verdict']} |")

dest = ROOT / "reports/rescoring/longhealth-letter.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1))

#!/usr/bin/env python3
"""Pre-registered confirmation of the capability tax on LongHealth (docs/prereg_longhealth_frontier.md).

Every reader answers LongHealth's 400 task-1 questions from the whole record and from BM25 cuts at 10, 20, 30,
50 and 70% of the words, with the benchmark's prompt and scoring (scripts/lh_common.py). The primary test: within
a family, does the accuracy lost by cutting, against the reader's own whole-record accuracy, grow with size?

  init      Build the items (and two extra document orders for the robustness readers); freeze the settings.
            The run stores ids and hashes only, never LongHealth text.
  answer    One reader, every condition, one model load, resumable.
  analyze   Accuracy by budget, the per-family slopes and verdicts, necessary disclosure, robustness.
  demo      The whole pipeline on a tiny invented benchmark with a stub model.

  python scripts/lhf_run.py init
  python scripts/lhf_run.py answer --run-dir RUN --reader qwen2.5-7b --batch-size 2
  python scripts/lhf_run.py analyze --run-dir RUN
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lh_common as L  # noqa: E402
import menu_common as M  # noqa: E402
import menu_run as R  # noqa: E402
import selqa_common as C  # noqa: E402

# ---- Pre-registered settings (docs/prereg_longhealth_frontier.md) --------------------------------------
BUDGETS = (0.1, 0.2, 0.3, 0.5, 0.7)          # shares of the record's words kept by the BM25 cut
PRIMARY_BUDGETS = (0.1, 0.2, 0.3, 0.5)        # the primary loss is the mean over these
FAMILIES = {
    "qwen2.5": ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b-awq", "qwen2.5-32b-awq"),
    "llama3": ("llama3.2-1b", "llama3.2-3b", "llama3.1-8b"),
    "gemma3": ("gemma3-1b", "gemma3-4b", "gemma3-12b"),
}
PRIMARY_FAMILY = "qwen2.5"
ROBUST_READERS = ("qwen2.5-7b", "qwen2.5-32b-awq")
ROBUST_ORDERS = (1, 2)                         # order 0 is the LongHealth study's seeded order
ROBUST_CONDITIONS = ("whole", "0.3")
NEAR = 0.02                                    # necessary disclosure: smallest budget within 2 points of the whole record
RESAMPLES = 2000
EXTRA_READERS = {
    "gemma3-1b": {"hf": "google/gemma-3-1b-it", "family": "gemma3", "params_b": 1.0},
    "gemma3-4b": {"hf": "google/gemma-3-4b-it", "family": "gemma3", "params_b": 4.3},
    "gemma3-12b": {"hf": "google/gemma-3-12b-it", "family": "gemma3", "params_b": 12.2},
}
OUT_ROOT = C.REPO_ROOT / "reports" / "longhealth_frontier"
# --------------------------------------------------------------------------------------------------------


def all_readers() -> List[str]:
    return sorted(set(L.readers()) | set(EXTRA_READERS))


def params_b(reader: str) -> float:
    return EXTRA_READERS[reader]["params_b"] if reader in EXTRA_READERS else L.params_b(reader)


def make_chat(reader: str, dry: bool, model_path, batch_size: int, awq_loader: str):
    if not dry and reader in EXTRA_READERS:
        M.READERS.setdefault(reader, EXTRA_READERS[reader])
    return L.make_chat(reader, dry, model_path, batch_size, awq_loader)


def conditions(reader: str, order: int) -> List[str]:
    if order == 0:
        return ["whole"] + [f"{b:g}" for b in BUDGETS]
    return list(ROBUST_CONDITIONS) if reader in ROBUST_READERS else []


def build(bench: Dict) -> Dict[int, List[Dict]]:
    """Items per document order; order 0 matches the LongHealth study's items exactly."""
    out = {}
    for order in (0, *ROBUST_ORDERS):
        items = L.build_items(bench, ("T1",), L.SEED + order)
        for it in items:
            it["order"] = order
            q = it["question"] + "\n" + it["options"]
            it["cuts"] = {f"{b:g}": L.bm25_cut(it["documents"], q, b) for b in BUDGETS}
        out[order] = items
    return out


def load_items(ident: Dict) -> Dict[int, List[Dict]]:
    bench_path = Path(ident["bench_path"]) if ident["dry_run"] else L.LH_PATH
    bench = L.load_benchmark(bench_path, check=not ident["dry_run"])
    if ident.get("patients"):
        bench = {k: bench[k] for k in ident["patients"]}
    built = build(bench)
    stored = {(r["order"], r["id"]): r for r in C.read_jsonl(Path(ident["run_dir"]) / "items.jsonl")}
    n = 0
    for order, items in built.items():
        for it in items:
            s = stored.get((order, it["id"]))
            if (not s or s["doc_sha"] != C.sha256_text(it["documents"])
                    or s["cut_sha"] != {k: C.sha256_text(v) for k, v in it["cuts"].items()}):
                raise SystemExit(f"item {it['id']} (order {order}) does not match what this run was initialized with")
            n += 1
    if n != len(stored):
        raise SystemExit("the rebuilt items differ in number from the stored ones")
    return built


def load_ident(run_dir: Path) -> Dict:
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    ident["run_dir"] = str(run_dir)
    return ident


def cmd_init(args) -> Path:
    git = R.git_state(); R.require_clean(git, args.dry_run)
    bench = L.load_benchmark(args.bench, check=not args.dry_run)
    patients = sorted(bench)[: args.patients] if args.patients else None
    if patients:
        bench = {k: bench[k] for k in patients}
    readers = [r for fam in args.families for r in FAMILIES[fam]]
    tag = "dryrun" if args.dry_run else ("smoke" if args.patients else "full")
    run_dir = args.out_root / f"{R.now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = [{"id": it["id"], "patient_id": it["patient_id"], "no": it["no"], "order": order,
             "doc_sha": C.sha256_text(it["documents"]), "cut_sha": {k: C.sha256_text(v) for k, v in it["cuts"].items()}}
            for order, items in build(bench).items() for it in items]
    identity = {"experiment": "longhealth-frontier", "prereg": "docs/prereg_longhealth_frontier.md", "git_commit": git["commit"],
                "dry_run": args.dry_run, "bench_path": str(args.bench.resolve()), "bench_sha256": C.sha256_file(args.bench),
                "longhealth_commit": L.LH_COMMIT, "families": list(args.families), "readers": readers, "patients": patients,
                "settings": {"budgets": BUDGETS, "primary_budgets": PRIMARY_BUDGETS, "robust_readers": ROBUST_READERS,
                             "robust_orders": ROBUST_ORDERS, "robust_conditions": ROBUST_CONDITIONS, "near": NEAR,
                             "seed": L.SEED, "answer_tokens": L.TOKENS["answer"], "resamples": RESAMPLES},
                "prompts_sha256": L.PROMPTS_SHA}
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": R.now()})
    R.write_jsonl(run_dir / "items.jsonl", rows)
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "init", "utc": R.now(), "host": socket.gethostname(), "dirty_paths": git["dirty_paths"]})
    print(f"RUN_DIR={run_dir}\n{len(rows)} items; readers: {', '.join(readers)}", flush=True)
    return run_dir


def read_answers(run_dir: Path, reader: str) -> Dict[str, str]:
    got: Dict[str, str] = {}
    for p in sorted((run_dir / "answers" / reader).glob("shard-*.jsonl")):
        for r in C.read_jsonl(p):
            if r["id"] in got and got[r["id"]] != r["text"]:
                raise SystemExit(f"{reader}: two different answers for {r['id']}")
            got[r["id"]] = r["text"]
    return got


def job_id(it: Dict, cond: str) -> str:
    return f"{it['id']}|{cond}|o{it['order']}"


def cmd_answer(args) -> None:
    run_dir = args.run_dir
    ident = load_ident(run_dir)
    dry = ident["dry_run"]
    git = R.git_state(); R.require_clean(git, dry)
    if not dry and git["commit"] != ident["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was initialized at {ident['git_commit']}")
    if args.reader not in ident["readers"]:
        raise SystemExit(f"--reader must be one of {ident['readers']}")
    built = load_items(ident)
    jobs = []
    for order, items in built.items():
        for it in items:
            for cond in conditions(args.reader, order):
                context = it["documents"] if cond == "whole" else it["cuts"][cond]
                jobs.append((job_id(it, cond), L.qa_messages(context, it)))
    k, n = (int(v) for v in args.shard.split("/"))
    mine = [j for j in jobs if int(C.sha256_text(j[0])[:8], 16) % n == k]
    out_dir = run_dir / "answers" / args.reader; out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shard-{k}-of-{n}.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in mine if j[0] not in done), key=lambda j: sum(len(m["content"]) for m in j[1]))
    engine = make_chat(args.reader, dry, args.model_path, args.batch_size, args.awq_loader)
    if not (out_dir / "engine.json").exists():
        C.write_json_new(out_dir / "engine.json", {**engine.identity, "first_shard_utc": R.now()})
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": f"answer {args.reader} {k}/{n}", "utc": R.now(), "host": socket.gethostname(),
                                               "dirty_paths": git["dirty_paths"], "engine": engine.identity, "batch_size": args.batch_size})
    print(f"answer [{args.reader}] shard {k}/{n}: {len(mine)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        texts = engine.generate([j[1] for j in chunk], L.TOKENS["answer"])
        with open(out, "a", encoding="utf-8") as f:
            for j, t in zip(chunk, texts):
                f.write(json.dumps({"id": j[0], "text": t}, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        print(f"answer [{args.reader}] {len(done) + start + len(chunk)}/{len(mine)}", flush=True)


# ---- analysis ------------------------------------------------------------------------------------------

def cluster_mean_ci(rows: Sequence[Dict], field: str, seed: int = L.SEED):
    by: Dict[str, List[float]] = {}
    for r in rows:
        by.setdefault(r["patient_id"], []).append(r[field])
    keys = sorted(by); rng = random.Random(seed); stats = []
    for _ in range(RESAMPLES):
        vals = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return M.mean([r[field] for r in rows]), [stats[int(0.025 * RESAMPLES)], stats[int(0.975 * RESAMPLES) - 1]]


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    rank = lambda v: {x: i for i, x in enumerate(sorted(set(v)))}
    rx, ry = rank(xs), rank(ys)
    a, b = [rx[x] for x in xs], [ry[y] for y in ys]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else None


def cmd_analyze(args) -> Path:
    ident = load_ident(args.run_dir)
    built = load_items(ident)
    base = built[0]
    res = {"run": args.run_dir.name, "generated_utc": R.now(), "blockers": ["dry run with stub model"] if ident["dry_run"] else [],
           "readers": {}, "families": {}, "robustness": {}}
    per_item: Dict[str, List[Dict]] = {}
    for r in ident["readers"]:
        ans = read_answers(args.run_dir, r)
        need = [job_id(it, c) for it in base for c in conditions(r, 0)]
        if not all(j in ans for j in need):
            res["blockers"].append(f"{r} incomplete ({sum(j in ans for j in need)}/{len(need)})")
            continue
        rows = []
        for it in base:
            row = {"patient_id": it["patient_id"], "id": it["id"]}
            for c in conditions(r, 0):
                a = ans[job_id(it, c)]
                row[f"acc_{c}"] = 1.0 if L.correct(a, it) else 0.0
                row[f"parsed_{c}"] = 1.0 if L.choice(a) else 0.0
            for b in BUDGETS:
                row[f"loss_{b:g}"] = row["acc_whole"] - row[f"acc_{b:g}"]
            row["loss_primary"] = M.mean([row[f"loss_{b:g}"] for b in PRIMARY_BUDGETS])
            rows.append(row)
        per_item[r] = rows
        acc = {c: cluster_mean_ci(rows, f"acc_{c}") for c in conditions(r, 0)}
        whole = acc["whole"][0]
        near = [b for b in BUDGETS if acc[f"{b:g}"][0] >= whole - NEAR]
        res["readers"][r] = {"params_b": params_b(r), "acc": {c: {"mean": v[0], "ci": v[1]} for c, v in acc.items()},
                             "loss_primary": dict(zip(("mean", "ci"), cluster_mean_ci(rows, "loss_primary"))),
                             "necessary_disclosure": min(near) if near else 1.0,
                             "parse_rate": M.mean([row[f"parsed_{c}"] for row in rows for c in conditions(r, 0)])}
    for fam in ident["families"]:
        present = [r for r in FAMILIES[fam] if r in per_item]
        if len(present) < 2:
            res["families"][fam] = {"readers": present, "verdict": "TOO FEW READERS"}
            continue
        sizes = {r: math.log2(params_b(r)) for r in present}
        c0 = sum(sizes.values()) / len(sizes)
        rows = [{"patient_id": x["patient_id"], "c": sizes[r] - c0, "loss": x["loss_primary"]} for r in present for x in per_item[r]]
        fit = M.cluster_bootstrap_ols(rows, lambda z: [1.0, z["c"]], 1, resamples=RESAMPLES)
        by_budget = {}
        for b in BUDGETS:
            rb = [{"patient_id": x["patient_id"], "c": sizes[r] - c0, "loss": x[f"loss_{b:g}"]} for r in present for x in per_item[r]]
            fb = M.cluster_bootstrap_ols(rb, lambda z: [1.0, z["c"]], 1, resamples=RESAMPLES)
            by_budget[f"{b:g}"] = {"slope": fb["estimate"], "ci": [fb["ci_low"], fb["ci_high"]]}
        dstar = [res["readers"][r]["necessary_disclosure"] for r in present]
        verdict = "HOLDS" if fit["ci_low"] > 0 else ("REVERSED" if fit["ci_high"] < 0 else "NOT SHOWN")
        res["families"][fam] = {"readers": present, "slope": fit["estimate"], "ci": [fit["ci_low"], fit["ci_high"]], "verdict": verdict,
                                "primary": fam == PRIMARY_FAMILY, "by_budget": by_budget,
                                "spearman_dstar_size": spearman([params_b(r) for r in present], dstar)}
    for r in ident["readers"]:
        if r not in ROBUST_READERS or r not in per_item:
            continue
        ans = read_answers(args.run_dir, r)
        losses = {}
        for order in (0, *ROBUST_ORDERS):
            items = built[order]
            ids = [(job_id(it, "whole"), job_id(it, "0.3")) for it in items]
            if not all(a in ans and b in ans for a, b in ids):
                losses = None
                break
            rows = [{"patient_id": it["patient_id"], "l": (1.0 if L.correct(ans[a], it) else 0.0) - (1.0 if L.correct(ans[b], it) else 0.0),
                     "w": 1.0 if L.correct(ans[a], it) else 0.0} for it, (a, b) in zip(items, ids)]
            losses[order] = {"acc_whole": M.mean([x["w"] for x in rows]), "loss_0.3": M.mean([x["l"] for x in rows])}
        res["robustness"][r] = losses
    md = R.write_report(args.run_dir, "analysis", res, render(res))
    print(f"ANALYSIS={md}", flush=True)
    return md


def render(res: Dict) -> str:
    f = R.fmt
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    conds = ["whole"] + [f"{b:g}" for b in BUDGETS]
    out = [f"# LongHealth capability-tax confirmation: {res['run']}", "", f"**{status}**", "",
           "Task-1 accuracy by the benchmark's rule; BM25 cuts keep the given share of the record's words. "
           "Loss: the reader's own whole-record accuracy minus its accuracy on the cut. 95% intervals resample patients.", "",
           "| Reader | Size (B) | " + " | ".join(("Whole" if c == "whole" else f"{float(c):.0%}") for c in conds) +
           " | Mean loss, 10-50% (95% CI) | Needed share | Parsed |", "|---|---:|" + "---:|" * len(conds) + "---|---:|---:|"]
    for r, v in res["readers"].items():
        lp = v["loss_primary"]
        out.append(f"| {r} | {v['params_b']:g} | " + " | ".join(f"{v['acc'][c]['mean']:.3f}" for c in conds) +
                   f" | {f(lp['mean'], 3, True)} ({f(lp['ci'][0], 3, True)} to {f(lp['ci'][1], 3, True)}) | {v['necessary_disclosure']:.0%} | {v['parse_rate']:.0%} |")
    out += ["", "## Does the loss from cutting grow with size? (per doubling, within each family)", "",
            "| Family | Readers | Slope of mean loss (95% CI) | Verdict | Spearman: needed share vs size |", "|---|---|---|---|---:|"]
    for fam, v in res["families"].items():
        if "slope" not in v:
            out.append(f"| {fam} | {', '.join(v['readers']) or 'none'} | | {v['verdict']} | |"); continue
        tag = " (primary)" if v["primary"] else ""
        rho = "" if v["spearman_dstar_size"] is None else f"{v['spearman_dstar_size']:+.2f}"
        out.append(f"| {fam}{tag} | {len(v['readers'])} | {f(v['slope'], 3, True)} ({f(v['ci'][0], 3, True)} to {f(v['ci'][1], 3, True)}) | **{v['verdict']}** | {rho} |")
    out += ["", "### By budget (slope per doubling)", "", "| Family | " + " | ".join(f"{b:.0%}" for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
    for fam, v in res["families"].items():
        if "by_budget" in v:
            out.append(f"| {fam} | " + " | ".join(f"{f(x['slope'], 3, True)} ({f(x['ci'][0], 3, True)} to {f(x['ci'][1], 3, True)})" for x in v["by_budget"].values()) + " |")
    if res["robustness"]:
        out += ["", "## Robustness to document order (whole record and 30% cut)", "", "| Reader | Order | Whole accuracy | Loss at 30% |", "|---|---:|---:|---:|"]
        for r, v in res["robustness"].items():
            if v is None:
                out.append(f"| {r} | incomplete | | |"); continue
            for order, x in v.items():
                out.append(f"| {r} | {order} | {x['acc_whole']:.3f} | {f(x['loss_0.3'], 3, True)} |")
    return "\n".join(out) + "\n"


def cmd_demo(args) -> Path:
    import lh_run as LR
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=True)
    bench = LR.tiny_benchmark(root / "bench.json")
    run_dir = cmd_init(argparse.Namespace(bench=bench, dry_run=True, families=("qwen2.5", "llama3"), patients=None, out_root=root / "runs"))
    for r in json.loads((run_dir / "manifest.json").read_text())["identity"]["readers"]:
        cmd_answer(argparse.Namespace(run_dir=run_dir, reader=r, shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq"))
    return cmd_analyze(argparse.Namespace(run_dir=run_dir))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="LongHealth capability-tax confirmation.")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--bench", type=Path, default=L.LH_PATH)
    i.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    i.add_argument("--patients", type=int, help="smoke tests only: the first N patients")
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = sub.add_parser("answer")
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--reader", required=True, choices=all_readers())
    a.add_argument("--shard", default="0/1")
    a.add_argument("--model-path")
    a.add_argument("--batch-size", type=int, default=2)
    a.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="autoawq")
    z = sub.add_parser("analyze"); z.add_argument("--run-dir", type=Path, required=True)
    d = sub.add_parser("demo"); d.add_argument("--out-root", default="/tmp/lhf_demo")
    args = p.parse_args(argv)
    {"init": cmd_init, "answer": cmd_answer, "analyze": cmd_analyze, "demo": cmd_demo}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

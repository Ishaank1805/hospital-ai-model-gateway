#!/usr/bin/env python3
"""LongHealth extension of the delegation study (docs/prereg_longhealth.md). Open models only.

  fetch     Download LongHealth's data at the pinned commit to data/external/longhealth/ and check its hash.
            The file is never committed (the authors ask that examples not be shared publicly).
  init      Build the items (tasks T1 and T3, 400 questions each) and freeze the settings. The run directory
            stores no LongHealth text: only ids and hashes, checked whenever the items are rebuilt.
  stage     One model, one step, resumable:
              p0_local      local model, whole documents                              (P0)
              p1_full       expert, whole documents                       --expert   (P1)
              p2_cut        expert, BM25 cut to 30% of the words          --expert   (P2)
              p3_rewrite    local model writes the facts it thinks are needed         (P3, step 1)
              p3_answer     expert answers from those facts               --expert   (P3, step 2)
              p4_plan       expert plans sub-questions without the documents --expert (P4, step 1)
              p4_execute    local model answers them from the documents   --expert   (P4, step 2)
              p4_aggregate  expert answers from the short answers         --expert   (P4, step 3)
  analyze   Accuracy (the benchmark's rule), disclosure, gold-evidence recall, P5 and the ladder, hypotheses.
  demo      Every stage on a tiny invented benchmark with stub models: a plumbing check, never a result.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deleg_common as D  # noqa: E402
import lh_common as L  # noqa: E402
import menu_common as M  # noqa: E402
import menu_run as R  # noqa: E402
import selqa_common as C  # noqa: E402

OUT_ROOT = C.REPO_ROOT / "reports" / "longhealth"
STAGES = {  # stage: (model role, needs --expert, prerequisite)
    "p0_local": ("local", False, None), "p1_full": ("expert", True, None), "p2_cut": ("expert", True, None),
    "p3_rewrite": ("local", False, None), "p3_answer": ("expert", True, "p3_rewrite"),
    "p4_plan": ("expert", True, None), "p4_execute": ("local", True, "p4_plan"), "p4_aggregate": ("expert", True, "p4_execute"),
}
POLICIES = ("P0", "P1", "P2", "P3", "P4", "P5", "LADDER")


# ---- data and items -------------------------------------------------------------------------------------

def cmd_fetch(args) -> None:
    L.LH_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not L.LH_PATH.exists():
        with urllib.request.urlopen(L.LH_URL, timeout=120) as r:
            L.LH_PATH.write_bytes(r.read())
    got = C.sha256_file(L.LH_PATH)
    if got != L.LH_SHA256:
        raise SystemExit(f"downloaded file has sha256 {got}, expected {L.LH_SHA256}")
    exclude = C.REPO_ROOT / ".git" / "info" / "exclude"
    if exclude.parent.exists():
        lines = exclude.read_text().splitlines() if exclude.exists() else []
        if "data/external/" not in lines:
            exclude.write_text("\n".join(lines + ["data/external/"]) + "\n")
    print(f"LongHealth data OK at {L.LH_PATH} (sha256 {got[:12]}...); data/external/ is excluded from git", flush=True)


def full_items(ident: Dict) -> List[Dict]:
    """Rebuild the items from the pinned data and check them against the hashes stored at init."""
    bench_path = Path(ident["bench_path"]) if ident["dry_run"] else L.LH_PATH   # real runs: the pinned file, checked by hash
    bench = L.load_benchmark(bench_path, check=not ident["dry_run"])
    if ident.get("patients"):
        bench = {k: bench[k] for k in ident["patients"]}
    items = L.build_items(bench, ident["tasks"], ident["settings"]["seed"])
    stored = {r["id"]: r for r in C.read_jsonl(Path(ident["run_dir"]) / "items.jsonl")}
    for it in items:
        it["cut"] = L.bm25_cut(it["documents"], it["question"] + "\n" + it["options"], ident["settings"]["cut_share"])
        s = stored.get(it["id"])
        if not s or s["doc_sha"] != C.sha256_text(it["documents"]) or s["cut_sha"] != C.sha256_text(it["cut"]):
            raise SystemExit(f"item {it['id']} does not match what this run was initialized with")
    if len(items) != len(stored):
        raise SystemExit("the rebuilt items differ in number from the stored ones")
    return items


def cmd_init(args) -> Path:
    git = R.git_state(); R.require_clean(git, args.dry_run)
    bench = L.load_benchmark(args.bench, check=not args.dry_run)
    patients = sorted(bench)[: args.patients] if args.patients else None   # smoke tests only
    if patients:
        bench = {k: bench[k] for k in patients}
    items = L.build_items(bench, args.tasks, L.SEED)
    tag = "dryrun" if args.dry_run else ("smoke" if args.patients else "full")
    run_dir = args.out_root / f"{R.now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for it in items:
        cut = L.bm25_cut(it["documents"], it["question"] + "\n" + it["options"], L.CUT_SHARE)
        rows.append({"id": it["id"], "task": it["task"], "patient_id": it["patient_id"], "no": it["no"],
                     "doc_sha": C.sha256_text(it["documents"]), "cut_sha": C.sha256_text(cut)})
    identity = {"experiment": "longhealth-delegation", "prereg": "docs/prereg_longhealth.md", "git_commit": git["commit"],
                "dry_run": args.dry_run, "run_dir": str(run_dir), "bench_path": str(args.bench.resolve()),
                "bench_sha256": C.sha256_file(args.bench), "longhealth_commit": L.LH_COMMIT,
                "local": args.local, "experts": list(args.experts), "tasks": list(args.tasks), "patients": patients,
                "settings": {"seed": L.SEED, "cut_share": L.CUT_SHARE, "t3_distractors": L.T3_DISTRACTORS,
                             "t3_max_words": L.T3_MAX_WORDS, "tokens": L.TOKENS, "max_subq": L.MAX_SUBQ},
                "prompts_sha256": L.PROMPTS_SHA}
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": R.now()})
    R.write_jsonl(run_dir / "items.jsonl", rows)
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "init", "utc": R.now(), "host": socket.gethostname(), "dirty_paths": git["dirty_paths"]})
    print(f"RUN_DIR={run_dir}\n{len(rows)} items ({', '.join(args.tasks)})", flush=True)
    return run_dir


# ---- stages -------------------------------------------------------------------------------------------

def stage_dir(run_dir: Path, stage: str, expert: Optional[str], local: str) -> Path:
    return run_dir / "stages" / stage / (local if stage in ("p0_local", "p3_rewrite") else expert)


def read_stage(run_dir: Path, stage: str, expert: Optional[str], local: str) -> Dict[str, str]:
    got: Dict[str, str] = {}
    for p in sorted(stage_dir(run_dir, stage, expert, local).glob("shard-*.jsonl")):
        for r in C.read_jsonl(p):
            if r["id"] in got and got[r["id"]] != r["text"]:
                raise SystemExit(f"{stage}: two different outputs for {r['id']}")
            got[r["id"]] = r["text"]
    return got


def load_ident(run_dir: Path) -> Dict:
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    ident["run_dir"] = str(run_dir)
    return ident


def cmd_stage(args) -> None:
    run_dir = args.run_dir
    ident = load_ident(run_dir)
    dry = ident["dry_run"]
    git = R.git_state(); R.require_clean(git, dry)
    if not dry and git["commit"] != ident["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was initialized at {ident['git_commit']}")
    role, needs_expert, _ = STAGES[args.stage]
    expert, local = args.expert, ident["local"]
    if needs_expert and expert not in ident["experts"]:
        raise SystemExit(f"--expert must be one of {ident['experts']}")
    items = full_items(ident)
    T = L.TOKENS
    jobs = []
    if args.stage == "p0_local":
        jobs = [(it["id"], L.qa_messages(it["documents"], it), T["answer"]) for it in items]
    elif args.stage == "p1_full":
        jobs = [(it["id"], L.qa_messages(it["documents"], it), T["answer"]) for it in items]
    elif args.stage == "p2_cut":
        jobs = [(it["id"], L.qa_messages(it["cut"], it), T["answer"]) for it in items]
    elif args.stage == "p3_rewrite":
        jobs = [(it["id"], L.rewrite_messages(it), T["rewrite"]) for it in items]
    elif args.stage == "p3_answer":
        facts = read_stage(run_dir, "p3_rewrite", None, local)
        if any(it["id"] not in facts for it in items):
            raise SystemExit("p3_rewrite is incomplete; run it first")
        jobs = [(it["id"], L.qa_messages(facts[it["id"]], it), T["answer"]) for it in items]
    elif args.stage == "p4_plan":
        jobs = [(it["id"], L.plan_messages(it), T["plan"]) for it in items]
    elif args.stage == "p4_execute":
        plans = read_stage(run_dir, "p4_plan", expert, local)
        if any(it["id"] not in plans for it in items):
            raise SystemExit(f"p4_plan for {expert} is incomplete; run it first")
        for it in items:
            subqs, _ = D.parse_subquestions(plans[it["id"]], it["question"])
            jobs += [(f"{it['id']}#{i}", L.execute_messages(it["documents"], q), T["execute"]) for i, q in enumerate(subqs)]
    elif args.stage == "p4_aggregate":
        plans = read_stage(run_dir, "p4_plan", expert, local)
        answers = read_stage(run_dir, "p4_execute", expert, local)
        for it in items:
            subqs, _ = D.parse_subquestions(plans[it["id"]], it["question"])
            ids = [f"{it['id']}#{i}" for i in range(len(subqs))]
            if any(i not in answers for i in ids):
                raise SystemExit(f"p4_execute for {expert} is incomplete; run it first")
            jobs.append((it["id"], L.qa_messages(L.facts_documents(subqs, [answers[i] for i in ids]), it), T["answer"]))

    k, n = (int(v) for v in args.shard.split("/"))
    mine = [j for j in jobs if int(C.sha256_text(j[0])[:8], 16) % n == k]
    out_dir = stage_dir(run_dir, args.stage, expert, local); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shard-{k}-of-{n}.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in mine if j[0] not in done), key=lambda j: sum(len(m["content"]) for m in j[1]))
    reader = local if role == "local" else expert
    engine = L.make_chat(reader, dry, args.model_path, args.batch_size, args.awq_loader)
    if not (out_dir / "engine.json").exists():
        C.write_json_new(out_dir / "engine.json", {**engine.identity, "stage": args.stage, "first_shard_utc": R.now()})
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": f"{args.stage} {reader} {k}/{n}", "expert": expert, "utc": R.now(),
                                               "host": socket.gethostname(), "dirty_paths": git["dirty_paths"], "engine": engine.identity})
    print(f"{args.stage} [{reader}{', for ' + expert if role == 'local' and expert else ''}] shard {k}/{n}: {len(mine)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        texts = engine.generate([j[1] for j in chunk], chunk[0][2]) if len({j[2] for j in chunk}) == 1 else None
        if texts is None:
            texts = [engine.generate([j[1]], j[2])[0] for j in chunk]
        with open(out, "a", encoding="utf-8") as f:
            for j, t in zip(chunk, texts):
                f.write(json.dumps({"id": j[0], "text": t}, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        print(f"{args.stage} [{reader}] {len(done) + start + len(chunk)}/{len(mine)}", flush=True)


# ---- analysis ------------------------------------------------------------------------------------------

def cluster_ci(rows: Sequence[Dict], field: str, resamples: int = 2000, seed: int = L.SEED):
    by: Dict[str, List[float]] = {}
    for r in rows:
        by.setdefault(r["patient_id"], []).append(r[field])
    keys = sorted(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        vals = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return M.mean([r[field] for r in rows]), [stats[int(0.025 * resamples)], stats[int(0.975 * resamples) - 1]]


def expert_rows(ident: Dict, items: List[Dict], expert: str) -> Optional[List[Dict]]:
    run_dir, local = Path(ident["run_dir"]), ident["local"]
    get = lambda s, e=expert: read_stage(run_dir, s, e, local)
    p0, p1, p2, facts, p3 = get("p0_local", None), get("p1_full"), get("p2_cut"), get("p3_rewrite", None), get("p3_answer")
    plans, p4x, p4 = get("p4_plan"), get("p4_execute"), get("p4_aggregate")
    if not all(it["id"] in d for it in items for d in (p0, p1, p2, facts, p3, plans, p4)):
        return None
    rows = []
    for it in items:
        i, docs = it["id"], it["documents"]
        subqs, _ = D.parse_subquestions(plans[i], it["question"])
        sub = [p4x[f"{i}#{j}"] for j in range(len(subqs))]
        pay = {"P0": "", "P1": docs, "P2": it["cut"], "P3": facts[i], "P4": "\n".join(sub)}
        ans = {"P0": p0[i], "P1": p1[i], "P2": p2[i], "P3": p3[i], "P4": p4[i]}
        # P5: the cut, unless the expert's choice differs from the local model's; then the whole documents
        ans["P5"], pay["P5"] = (p2[i], it["cut"]) if L.agree(p2[i], p0[i]) else (p1[i], docs)
        # the ladder: decomposition, then the cut, then the whole documents; accept a rung when the choices agree
        if L.agree(p4[i], p0[i]):
            ans["LADDER"], pay["LADDER"], rung = p4[i], pay["P4"], "P4"
        elif L.agree(p2[i], p0[i]):
            ans["LADDER"], pay["LADDER"], rung = p2[i], pay["P4"] + "\n" + it["cut"], "P2"
        else:
            ans["LADDER"], pay["LADDER"], rung = p1[i], docs, "P1"
        row = {"id": i, "task": it["task"], "patient_id": it["patient_id"], "rung": rung,
               "subq_not_stated": sum("not stated" in s.lower() for s in sub) / len(sub)}
        for p in POLICIES:
            ws, _ = L.disclosure(docs, pay[p])
            row[f"{p}_acc"] = 1.0 if L.correct(ans[p], it) else 0.0
            row[f"{p}_share"] = ws
            row[f"{p}_parsed"] = L.choice(ans[p]) is not None
            ev = L.evidence_recall(it["evidence"], pay[p])
            row[f"{p}_evidence"] = ev
        rows.append(row)
    return rows


def paired(rows, a, b, field):
    diff = [{"patient_id": r["patient_id"], "d": r[f"{a}_{field}"] - r[f"{b}_{field}"]} for r in rows]
    m, ci = cluster_ci(diff, "d")
    return {"mean": m, "ci": ci}


def cmd_analyze(args) -> Path:
    ident = load_ident(args.run_dir)
    items = full_items(ident)
    data = {e: expert_rows(ident, items, e) for e in ident["experts"]}
    data = {e: r for e, r in data.items() if r is not None}
    if not data:
        raise SystemExit("no expert has every stage complete yet")
    res = {"run": args.run_dir.name, "generated_utc": R.now(), "local": ident["local"], "experts": list(data),
           "blockers": (["dry run with stub models"] if ident["dry_run"] else []) + ([] if len(data) == len(ident["experts"]) else ["incomplete experts"]),
           "tables": {}, "hypotheses": {}, "slopes": {}, "rungs": {}, "parse_rate": {}}
    for task in ident["tasks"]:
        for e, rows in data.items():
            tr = [r for r in rows if r["task"] == task]
            tab = {}
            for p in POLICIES:
                acc, ci = cluster_ci(tr, f"{p}_acc")
                ev = [r[f"{p}_evidence"] for r in tr if r[f"{p}_evidence"] is not None]
                tab[p] = {"acc": acc, "ci": ci, "share": M.mean([r[f"{p}_share"] for r in tr]),
                          "evidence": M.mean(ev) if ev else None, "parsed": M.mean([1.0 if r[f"{p}_parsed"] else 0.0 for r in tr])}
            res["tables"][f"{task}|{e}"] = tab
            res["rungs"][f"{task}|{e}"] = {k: sum(r["rung"] == k for r in tr) / len(tr) for k in ("P4", "P2", "P1")}
    # hypotheses on T1
    t1 = {e: [r for r in rows if r["task"] == "T1"] for e, rows in data.items()}
    if t1 and all(t1.values()):
        largest = max(data, key=lambda e: L.params_b(e))
        res["hypotheses"]["H1_headroom"] = paired(t1[largest], "P1", "P0", "acc") | {"expert": largest}
        for e, rows in t1.items():
            h2 = paired(rows, "LADDER", "P1", "acc"); share = M.mean([r["LADDER_share"] for r in rows])
            h3 = paired(rows, "LADDER", "P4", "acc")
            h4a, h4s = paired(rows, "LADDER", "P5", "acc"), paired(rows, "LADDER", "P5", "share")
            res["hypotheses"][e] = {
                "H2": {"acc_diff": h2, "share": share, "verdict": "MATCHES" if (h2["ci"][0] > -0.03 and share < 0.70) else "NOT SHOWN"},
                "H3": {"acc_diff": h3, "verdict": "BETTER" if h3["ci"][0] > 0 else "NOT SHOWN"},
                "H4": {"acc_diff": h4a, "share_diff": h4s, "verdict": "BETTER" if (h4s["ci"][1] < 0 and h4a["ci"][0] > -0.02) else "NOT SHOWN"}}
        if len(t1) >= 2:
            sizes = {e: math.log2(L.params_b(e)) for e in t1}
            c0 = sum(sizes.values()) / len(sizes)
            for p in ("P1", "P2", "P3", "P4", "LADDER"):
                res["slopes"][p] = {}
                for field in ("share", "acc"):
                    rows = [{"patient_id": r["patient_id"], "c": sizes[e] - c0, "loss": r[f"{p}_{field}"]} for e in t1 for r in t1[e]]
                    fit = M.cluster_bootstrap_ols(rows, lambda z: [1.0, z["c"]], 1, resamples=1000)
                    res["slopes"][p][field] = {"slope": fit["estimate"], "ci": [fit["ci_low"], fit["ci_high"]]}
    md = R.write_report(args.run_dir, "analysis", res, render(res))
    print(f"ANALYSIS={md}", flush=True)
    return md


def render(res: Dict) -> str:
    f = R.fmt
    names = {"P0": "local only", "P1": "expert, whole documents", "P2": "expert, BM25 cut (30%)", "P3": "rewrite: local facts",
             "P4": "decompose: expert plans, local reads", "P5": "cut, escalate on disagreement", "LADDER": "ladder: decompose, cut, whole"}
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    out = [f"# LongHealth delegation study: {res['run']}", "", f"**{status}**", "",
           f"Local model {res['local']}. Accuracy by the benchmark's rule, with 95% intervals from resampling patients. "
           "Words sent: share of the documents' clinical words that reach the expert. Evidence: share of the gold evidence's words that reach it (T1).", ""]
    for key, tab in res["tables"].items():
        task, e = key.split("|")
        out += [f"## {task}, expert {e}", "", "| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |", "|---|---|---:|---:|---:|"]
        for p, v in tab.items():
            ev = "" if v["evidence"] is None else f"{v['evidence']:.2f}"
            out.append(f"| {p}: {names[p]} | {v['acc']:.3f} ({v['ci'][0]:.3f} to {v['ci'][1]:.3f}) | {v['share']:.2f} | {ev} | {v['parsed']:.0%} |")
        g = res["rungs"][key]
        out += ["", f"Ladder ended at decompose {g['P4']:.0%}, cut {g['P2']:.0%}, whole {g['P1']:.0%}.", ""]
    h = res["hypotheses"]
    if h:
        hh = h["H1_headroom"]
        out += ["## Hypotheses (T1)", "", f"H1, headroom: {hh['expert']} with the whole documents minus the local model alone: "
                f"{f(hh['mean'], 3, True)} ({f(hh['ci'][0], 3, True)} to {f(hh['ci'][1], 3, True)}).", "",
                "| Expert | H2 ladder vs whole documents (accuracy, share) | H3 ladder vs decompose | H4 ladder vs cut-and-escalate (accuracy, share) |", "|---|---|---|---|"]
        for e in res["experts"]:
            v = h.get(e)
            if not v:
                continue
            c = lambda d: f"{f(d['mean'], 3, True)} ({f(d['ci'][0], 3, True)} to {f(d['ci'][1], 3, True)})"
            out.append(f"| {e} | {c(v['H2']['acc_diff'])}, {v['H2']['share']:.2f}: **{v['H2']['verdict']}** | {c(v['H3']['acc_diff'])}: **{v['H3']['verdict']}** | "
                       f"{c(v['H4']['acc_diff'])}, {c(v['H4']['share_diff'])}: **{v['H4']['verdict']}** |")
    if res["slopes"]:
        out += ["", "## Change per doubling of expert size (T1)", "", "| Policy | Words sent | Accuracy |", "|---|---|---|"]
        for p, v in res["slopes"].items():
            c = lambda k: f"{f(v[k]['slope'], 3, True)} ({f(v[k]['ci'][0], 3, True)} to {f(v[k]['ci'][1], 3, True)})"
            out.append(f"| {p} | {c('share')} | {c('acc')} |")
    return "\n".join(out) + "\n"


# ---- demo ----------------------------------------------------------------------------------------------

def tiny_benchmark(path: Path) -> Path:
    """Three invented patients (not LongHealth content), shaped like the benchmark."""
    rng = random.Random(7)
    words = "fever cough anemia warfarin insulin biopsy relapse stent dialysis sepsis lymphoma infusion".split()
    bench = {}
    for p in range(3):
        texts = {f"text_{t}": " ".join(f"On day {d} the patient received {rng.choice(words)} and {rng.choice(words)}." for d in range(40)) for t in range(3)}
        qs = []
        for n in range(4):
            opts = rng.sample(words, 5)
            qs.append({"No": n, "question": f"Which treatment came first in case {p}?", **{f"answer_{l}": o for l, o in zip("abcde", opts)},
                       "correct": opts[n % 5], "answer_location": {"text_0": {"start": [0.1], "end": [0.12]}}})
        bench[f"patient_{p:02d}"] = {"texts": texts, "name": "x", "birthday": "x", "diagnosis": "x", "questions": qs}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bench))
    return path


def cmd_demo(args) -> Path:
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=True)
    bench = tiny_benchmark(root / "bench.json")
    experts = ("qwen2.5-7b", "qwen2.5-14b")
    run_dir = cmd_init(argparse.Namespace(bench=bench, dry_run=True, local="llama3.2-1b", experts=experts, tasks=L.TASKS, patients=None, out_root=root / "runs"))
    common = dict(run_dir=run_dir, shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq")
    for s in ("p0_local", "p3_rewrite"):
        cmd_stage(argparse.Namespace(stage=s, expert=None, **common))
    for e in experts:
        for s in ("p1_full", "p2_cut", "p3_answer", "p4_plan", "p4_execute", "p4_aggregate"):
            cmd_stage(argparse.Namespace(stage=s, expert=e, **common))
    return cmd_analyze(argparse.Namespace(run_dir=run_dir))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="LongHealth extension of the delegation study.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    i = sub.add_parser("init")
    i.add_argument("--bench", type=Path, default=L.LH_PATH)
    i.add_argument("--local", default=L.LOCAL, choices=L.readers())
    i.add_argument("--experts", nargs="+", default=list(L.EXPERTS), choices=L.readers())
    i.add_argument("--tasks", nargs="+", default=list(L.TASKS), choices=L.TASKS)
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--patients", type=int, help="smoke tests only: the first N patients")
    i.add_argument("--out-root", type=Path, default=OUT_ROOT)
    s = sub.add_parser("stage")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--stage", required=True, choices=sorted(STAGES))
    s.add_argument("--expert", choices=L.readers())
    s.add_argument("--shard", default="0/1")
    s.add_argument("--model-path")
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="autoawq")
    a = sub.add_parser("analyze"); a.add_argument("--run-dir", type=Path, required=True)
    d = sub.add_parser("demo"); d.add_argument("--out-root", default="/tmp/lh_demo")
    args = p.parse_args(argv)
    if args.cmd == "stage" and STAGES[args.stage][1] and not args.expert:
        p.error(f"{args.stage} needs --expert")
    {"fetch": cmd_fetch, "init": cmd_init, "stage": cmd_stage, "analyze": cmd_analyze, "demo": cmd_demo}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The delegation study, start to finish (docs/prereg_delegation.md). One run directory under
reports/delegation/ holds everything; it reads, never writes, the menu study's run.

  init      Pick the patients (300 calibration and 200 test per question type, the first in each pinned set),
            link each to the menu run's stored answers, and freeze the settings.
  stage     One model, one step of one protocol, resumable:
              p0_local       local model, whole note                                 (P0)
              p3_rewrite     local model writes the facts it thinks are needed       (P3, step 1)
              p3_answer      cloud model answers from those facts         --remote   (P3, step 2)
              p4_plan        cloud model plans sub-questions, no record   --remote   (P4, step 1)
              p4_execute     local model answers them from the whole note --remote   (P4, step 2)
              p4_aggregate   cloud model combines the short answers       --remote   (P4, step 3)
  analyze   Quality, disclosure, the capability slopes, the paired comparisons and the certificates.
  demo      Every stage on the menu study's demo data with stub models: a plumbing check, never a result.

  python scripts/deleg_run.py init --menu-run reports/menu/<clean run>
  python scripts/deleg_run.py stage --run-dir RUN --stage p4_plan --remote qwen2.5-14b
  python scripts/deleg_run.py analyze --run-dir RUN
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import socket
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deleg_common as D  # noqa: E402
import menu_common as M  # noqa: E402
import menu_run as R  # noqa: E402
import selqa_common as C  # noqa: E402

OUT_ROOT = C.REPO_ROOT / "reports" / "delegation"
STAGES = {  # stage: (model role, needs --remote, prerequisite stage, output key)
    "p0_local": ("local", False, None),
    "p3_rewrite": ("local", False, None),
    "p3_answer": ("remote", True, "p3_rewrite"),
    "p4_plan": ("remote", True, None),
    "p4_execute": ("local", True, "p4_plan"),
    "p4_aggregate": ("remote", True, "p4_execute"),
}


# ---- storage --------------------------------------------------------------------------------------------

def stage_dir(run_dir: Path, stage: str, remote: Optional[str], local: str) -> Path:
    if stage in ("p0_local", "p3_rewrite"):
        return run_dir / "stages" / stage / local
    return run_dir / "stages" / stage / remote


def read_stage(run_dir: Path, stage: str, remote: Optional[str], local: str) -> Dict[str, str]:
    got: Dict[str, str] = {}
    for p in sorted(stage_dir(run_dir, stage, remote, local).glob("shard-*.jsonl")):
        for r in C.read_jsonl(p):
            if r["id"] in got and got[r["id"]] != r["text"]:
                raise SystemExit(f"{stage}: two different outputs for {r['id']}")
            got[r["id"]] = r["text"]
    return got


def item_id(it: Dict) -> str:
    return f"{it['role']}:{it['patient_id']}"


# ---- init ----------------------------------------------------------------------------------------------

def cmd_init(args) -> Path:
    git = R.git_state(); R.require_clean(git, args.dry_run)
    menu_dir = args.menu_run.resolve()
    menu = R.Run(menu_dir)
    sets, data_identity = R.load_sets(args.lock, args.dry_run, None)
    if not args.dry_run and data_identity["lock_sha256"] != menu.identity["data"]["lock_sha256"]:
        raise SystemExit("the menu run was scored from a different set lock than the one given")
    readers = set(menu.readers())
    missing = [r for r in (*args.remotes, ) if r not in readers or not menu.complete(r)]
    if missing:
        raise SystemExit(f"the menu run has no complete answers for {missing}")
    sizes = {"calibration": args.calibration, "test": args.test}
    items = []
    for role, per in sizes.items():
        taken = collections.Counter()
        for rec in sets[role]:
            if taken[rec["qtype"]] >= per:
                continue
            p = menu.by_patient[(role, rec["patient_id"])]
            items.append({"role": role, "patient_id": rec["patient_id"], "qtype": rec["qtype"], "question": rec["question"],
                          "gold": rec["answer"], "note": rec["note"], "spans": p["spans"], "grounding": rec.get("grounding"),
                          "full_key": menu.plan[(role, rec["patient_id"], "full")]["key"],
                          "cut_key": menu.plan[(role, rec["patient_id"], D.CUT)]["key"]})
            taken[rec["qtype"]] += 1
        short = {q: per - taken[q] for q in M.QTYPE_ORDER if taken[q] < per}
        if short:
            raise SystemExit(f"{role}: too few patients for {short}")
    tag = "dryrun" if args.dry_run else "full"
    run_dir = args.out_root / f"{R.now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    identity = {"experiment": "delegation", "prereg": "docs/prereg_delegation.md", "git_commit": git["commit"],
                "dry_run": args.dry_run, "menu_run": str(menu_dir.relative_to(C.REPO_ROOT)) if C.REPO_ROOT in menu_dir.parents else str(menu_dir),
                "menu_manifest_sha256": C.sha256_file(menu_dir / "manifest.json"), "data": data_identity,
                "local": args.local, "remotes": list(args.remotes), "per_type": sizes, "cut": D.CUT,
                "settings": {"max_subq": D.MAX_SUBQ, "tokens": D.TOKENS, "cover": D.COVER, "escalate_below": D.ESCALATE_BELOW,
                             "quality_target": D.QUALITY_TARGET, "delta": D.DELTA, "flat_slope": D.FLAT_SLOPE, "seed": D.SEED},
                "prompts_sha256": D.PROMPTS_SHA}
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": R.now()})
    R.write_jsonl(run_dir / "items.jsonl", items)
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "init", "utc": R.now(), "host": socket.gethostname(), "dirty_paths": git["dirty_paths"]})
    print(f"RUN_DIR={run_dir}\n{len(items)} items ({sizes['calibration']} calibration and {sizes['test']} test per type)", flush=True)
    return run_dir


# ---- stage ---------------------------------------------------------------------------------------------

def cmd_stage(args) -> None:
    run_dir = args.run_dir
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    dry = ident["dry_run"]
    git = R.git_state(); R.require_clean(git, dry)
    if not dry and git["commit"] != ident["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was initialized at {ident['git_commit']}")
    role, needs_remote, prereq = STAGES[args.stage]
    remote = args.remote
    if needs_remote and remote not in ident["remotes"]:
        raise SystemExit(f"--remote must be one of {ident['remotes']}")
    local = ident["local"]
    reader = local if role == "local" else remote
    items = C.read_jsonl(run_dir / "items.jsonl")

    # what to generate
    jobs: List[Tuple[str, List[Dict[str, str]], int]] = []
    if args.stage == "p0_local":
        jobs = [(item_id(it), D.qa_messages(it["note"], it["question"]), D.TOKENS["answer"]) for it in items]
    elif args.stage == "p3_rewrite":
        jobs = [(item_id(it), D.rewrite_messages(it["note"], it["question"]), D.TOKENS["rewrite"]) for it in items]
    elif args.stage == "p3_answer":
        facts = read_stage(run_dir, "p3_rewrite", None, local)
        missing = [item_id(it) for it in items if item_id(it) not in facts]
        if missing:
            raise SystemExit(f"p3_rewrite is incomplete ({len(missing)} items to go); run it first")
        jobs = [(item_id(it), D.qa_messages(facts[item_id(it)], it["question"]), D.TOKENS["answer"]) for it in items]
    elif args.stage == "p4_plan":
        jobs = [(item_id(it), D.plan_messages(it["question"]), D.TOKENS["plan"]) for it in items]
    elif args.stage == "p4_execute":
        plans = read_stage(run_dir, "p4_plan", remote, local)
        missing = [item_id(it) for it in items if item_id(it) not in plans]
        if missing:
            raise SystemExit(f"p4_plan for {remote} is incomplete ({len(missing)} items to go); run it first")
        for it in items:
            subqs, _ = D.parse_subquestions(plans[item_id(it)], it["question"])
            jobs += [(f"{item_id(it)}:{i}", D.execute_messages(it["note"], q), D.TOKENS["execute"]) for i, q in enumerate(subqs)]
    elif args.stage == "p4_aggregate":
        plans = read_stage(run_dir, "p4_plan", remote, local)
        answers = read_stage(run_dir, "p4_execute", remote, local)
        for it in items:
            subqs, _ = D.parse_subquestions(plans[item_id(it)], it["question"])
            ids = [f"{item_id(it)}:{i}" for i in range(len(subqs))]
            if any(i not in answers for i in ids):
                raise SystemExit(f"p4_execute for {remote} is incomplete; run it first")
            jobs.append((item_id(it), D.qa_messages(D.p4_payload(subqs, [answers[i] for i in ids]), it["question"]), D.TOKENS["answer"]))

    k, n = (int(v) for v in args.shard.split("/"))
    mine = [j for j in jobs if int(C.sha256_text(j[0])[:8], 16) % n == k]
    out_dir = stage_dir(run_dir, args.stage, remote, local); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shard-{k}-of-{n}.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in mine if j[0] not in done), key=lambda j: sum(len(m["content"]) for m in j[1]))
    engine = D.make_chat(reader, dry, args.model_path, args.batch_size, args.awq_loader)
    record = out_dir / "engine.json"
    if not record.exists():
        C.write_json_new(record, {**engine.identity, "stage": args.stage, "first_shard_utc": R.now()})
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": f"{args.stage} {reader} {k}/{n}", "remote": remote, "utc": R.now(),
                                               "host": socket.gethostname(), "dirty_paths": git["dirty_paths"], "engine": engine.identity})
    print(f"{args.stage} [{reader}{', for ' + remote if role == 'local' and remote else ''}] shard {k}/{n}: {len(mine)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        # group by max_new_tokens so each batch generates to one limit
        results: Dict[str, str] = {}
        for limit in sorted({j[2] for j in chunk}):
            part = [j for j in chunk if j[2] == limit]
            for j, text in zip(part, engine.generate([j[1] for j in part], limit)):
                results[j[0]] = text
        with open(out, "a", encoding="utf-8") as f:
            for j in chunk:
                f.write(json.dumps({"id": j[0], "text": results[j[0]]}, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        print(f"{args.stage} [{reader}] shard {k}/{n}: {len(done) + start + len(chunk)}/{len(mine)}", flush=True)


# ---- analyze -------------------------------------------------------------------------------------------

def policy_rows(run_dir: Path, ident: Dict, items: List[Dict], remote: str, menu: "R.Run", contexts: Dict[str, str]) -> Optional[Dict[str, List[Dict]]]:
    """Per policy, per item: F1, drop against the remote's whole note, disclosure shares. None if incomplete."""
    local = ident["local"]
    ans = menu.answers(remote)
    p0 = read_stage(run_dir, "p0_local", None, local)
    facts = read_stage(run_dir, "p3_rewrite", None, local)
    p3 = read_stage(run_dir, "p3_answer", remote, local)
    plans = read_stage(run_dir, "p4_plan", remote, local)
    p4x = read_stage(run_dir, "p4_execute", remote, local)
    p4 = read_stage(run_dir, "p4_aggregate", remote, local)
    need = [item_id(it) for it in items]
    if not all(i in p0 and i in p3 and i in p4 and i in facts and i in plans for i in need):
        return None
    out = {p: [] for p in D.POLICIES}
    for it in items:
        i = item_id(it)
        ref = ans[it["full_key"]]; cut = ans[it["cut_key"]]
        base = C.squad_f1(ref, it["gold"])
        subqs, fallback = D.parse_subquestions(plans[i], it["question"])
        local_answers = [p4x[f"{i}:{j}"] for j in range(len(subqs))]
        esc = D.escalate(p0[i], cut)
        cases = {
            "P0": (p0[i], ""),
            "P1": (ref, it["note"]),
            "P2": (cut, contexts[it["cut_key"]]),
            "P3": (p3[i], facts[i]),
            "P4": (p4[i], D.p4_disclosed(local_answers)),
            "P5": ((ref, it["note"]) if esc else (cut, contexts[it["cut_key"]])),
        }
        for pol, (answer, payload) in cases.items():
            f1 = C.squad_f1(answer, it["gold"])
            ws, ss = D.disclosure(it["note"], it["spans"], payload)
            row = {"id": i, "patient_id": it["patient_id"], "role": it["role"], "qtype": it["qtype"], "f1": f1, "drop": base - f1,
                   "word_share": ws, "sentence_share": ss}
            if pol == "P4":
                row["subquestions"] = len(subqs); row["fallback"] = fallback
            if pol == "P5":
                row["escalated"] = esc
            out[pol].append(row)
    return out


def summarize(rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    lo, hi = M.bootstrap(lambda idx: M.mean([rows[i]["drop"] for i in idx]), n)
    return {"n": n, "f1": M.mean([r["f1"] for r in rows]), "drop": M.mean([r["drop"] for r in rows]), "drop_ci": [lo, hi],
            "word_share": M.mean([r["word_share"] for r in rows]), "sentence_share": M.mean([r["sentence_share"] for r in rows])}


def paired(a: Sequence[Dict], b: Sequence[Dict], field: str) -> Dict:
    bb = {r["id"]: r for r in b}
    d = [r[field] - bb[r["id"]][field] for r in a if r["id"] in bb]
    lo, hi = M.bootstrap(lambda idx: M.mean([d[i] for i in idx]), len(d))
    return {"mean": M.mean(d), "ci": [lo, hi], "n": len(d)}


def cmd_analyze(args) -> Path:
    run_dir = args.run_dir
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    menu_dir = Path(ident["menu_run"]); menu_dir = menu_dir if menu_dir.is_absolute() else C.REPO_ROOT / menu_dir
    menu = R.Run(menu_dir)
    contexts = {j["key"]: j["context"] for j in C.read_jsonl(menu_dir / "jobs.jsonl")}
    items = C.read_jsonl(run_dir / "items.jsonl")
    by_remote = {}
    for r in ident["remotes"]:
        rows = policy_rows(run_dir, ident, items, r, menu, contexts)
        if rows is not None:
            by_remote[r] = rows
    if not by_remote:
        raise SystemExit("no cloud model has every stage complete yet")
    sizes = {r: math.log2(M.READERS[r]["params_b"]) for r in by_remote}
    c0 = sum(sizes.values()) / len(sizes)
    test = {r: {p: [x for x in rows[p] if x["role"] == "test"] for p in D.POLICIES} for r, rows in by_remote.items()}
    cal = {r: {p: [x for x in rows[p] if x["role"] == "calibration"] for p in D.POLICIES} for r, rows in by_remote.items()}

    table = {r: {p: summarize(test[r][p]) for p in D.POLICIES} for r in by_remote}
    by_type = {r: {p: {q: summarize([x for x in test[r][p] if x["qtype"] == q]) for q in M.QTYPE_ORDER} for p in ("P2", "P3", "P4")} for r in by_remote}

    # capability slopes per policy: change per doubling of cloud model size (patient-cluster bootstrap)
    slopes = {}
    if len(by_remote) >= 2:
        for p in ("P2", "P3", "P4", "P5"):
            slopes[p] = {}
            for field in ("word_share", "drop", "f1"):
                rows = [{"patient_id": x["id"], "c": sizes[r] - c0, "loss": x[field]} for r in by_remote for x in test[r][p]]
                fit = M.cluster_bootstrap_ols(rows, lambda z: [1.0, z["c"]], 1, resamples=1000)
                slopes[p][field] = {"slope": fit["estimate"], "ci": [fit["ci_low"], fit["ci_high"]]}
    h1 = None
    if "P2" in slopes:
        lo = slopes["P2"]["drop"]["ci"][0]
        h1 = "HOLDS" if lo > 0 else "NOT SHOWN"
    h2 = None
    if "P4" in slopes:
        s = slopes["P4"]["word_share"]
        h2 = "FLAT" if s["ci"][1] < D.FLAT_SLOPE else ("RISES" if s["ci"][0] > 0 else "NOT SHOWN FLAT")

    # H3: decomposition against the cut note, paired, per cloud model
    h3 = {}
    for r in by_remote:
        share = paired(test[r]["P4"], test[r]["P2"], "word_share"); drop = paired(test[r]["P4"], test[r]["P2"], "drop")
        h3[r] = {"share_diff": share, "drop_diff": drop, "verdict": "BETTER" if (share["ci"][1] < 0 and drop["ci"][1] < 0.01) else "NOT SHOWN"}

    # certificates on the calibration patients, one test per policy and cloud model
    level = D.DELTA / (len(D.CLOUD_POLICIES_TESTED) * len(by_remote))
    certs = {r: {p: {**M.pvalues([x["drop"] for x in cal[r][p]], level), "mean_drop": M.mean([x["drop"] for x in cal[r][p]])} for p in D.CLOUD_POLICIES_TESTED} for r in by_remote}
    for r in certs:
        for p in certs[r]:
            certs[r][p]["certified"] = certs[r][p]["p"] <= level

    p4_stats = {r: {"mean_subquestions": M.mean([x["subquestions"] for x in by_remote[r]["P4"]]),
                    "fallback_rate": M.mean([1.0 if x["fallback"] else 0.0 for x in by_remote[r]["P4"]]),
                    "p5_escalation_rate": M.mean([1.0 if x["escalated"] else 0.0 for x in test[r]["P5"]])} for r in by_remote}
    blockers = (["dry run with stub models"] if ident["dry_run"] else []) + ([] if len(by_remote) == len(ident["remotes"]) else [f"incomplete cloud models: {sorted(set(ident['remotes']) - set(by_remote))}"])
    result = {"run": run_dir.name, "generated_utc": R.now(), "blockers": blockers, "local": ident["local"], "remotes": list(by_remote),
              "test": table, "by_qtype": by_type, "slopes": slopes, "h1_verdict": h1, "h2_verdict": h2, "h3": h3, "certificates": certs,
              "certificate_level": level, "p4_stats": p4_stats}
    md = R.write_report(run_dir, "analysis", result, render(result))
    print(f"ANALYSIS={md}", flush=True)
    return md


def render(res: Dict) -> str:
    f = R.fmt
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    names = {"P0": "local only, whole note", "P1": "cloud, whole note (reference)", "P2": f"cloud, cut note ({D.CUT})",
             "P3": "rewrite: local facts, cloud answers", "P4": "decompose: cloud plans, local reads", "P5": "local check, escalate on conflict"}
    L = [f"# Delegation study: {res['run']}", "", f"**{status}**", "",
         f"Local model {res['local']}; cloud models {', '.join(res['remotes'])}. Test patients; F1 lost is against the same "
         "cloud model reading the whole note; shares are of the note's clinical words and sentences that reach the cloud.", ""]
    for r in res["remotes"]:
        L += [f"## {r}", "", "| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |", "|---|---:|---|---:|---:|"]
        for p in D.POLICIES:
            v = res["test"][r][p]
            L.append(f"| {p}: {names[p]} | {v['f1']:.3f} | {f(v['drop'], 3, True)} ({f(v['drop_ci'][0], 3, True)} to {f(v['drop_ci'][1], 3, True)}) | {v['word_share']:.2f} | {v['sentence_share']:.2f} |")
        s = res["p4_stats"][r]
        L += ["", f"P4 asked {s['mean_subquestions']:.2f} sub-questions on average (fallback to the original question {s['fallback_rate']:.1%}); "
                  f"P5 escalated {s['p5_escalation_rate']:.1%} of test questions.", ""]
    if res["slopes"]:
        L += ["## How each policy changes per doubling of cloud model size", "", "| Policy | Words sent | F1 lost | F1 |", "|---|---|---|---|"]
        for p, v in res["slopes"].items():
            cell = lambda k: f"{f(v[k]['slope'], 3, True)} ({f(v[k]['ci'][0], 3, True)} to {f(v[k]['ci'][1], 3, True)})"
            L.append(f"| {p} | {cell('word_share')} | {cell('drop')} | {cell('f1')} |")
        L += ["", f"**H1 (the cut note costs more as the cloud model grows): {res['h1_verdict']}**", "",
              f"**H2 (decomposition's disclosure stays flat as the cloud model grows): {res['h2_verdict']}**", ""]
    L += ["## H3: decomposition against the cut note (paired, test)", "", "| Cloud model | Words sent, P4 minus P2 | F1 lost, P4 minus P2 | Verdict |", "|---|---|---|---|"]
    for r, v in res["h3"].items():
        L.append(f"| {r} | {f(v['share_diff']['mean'], 3, True)} ({f(v['share_diff']['ci'][0], 3, True)} to {f(v['share_diff']['ci'][1], 3, True)}) | "
                 f"{f(v['drop_diff']['mean'], 3, True)} ({f(v['drop_diff']['ci'][0], 3, True)} to {f(v['drop_diff']['ci'][1], 3, True)}) | {v['verdict']} |")
    L += ["", f"## Certificates (calibration patients, level {res['certificate_level']:.4f} per test)", "", "| Cloud model | " + " | ".join(D.CLOUD_POLICIES_TESTED) + " |", "|---|" + "---|" * len(D.CLOUD_POLICIES_TESTED)]
    for r, per in res["certificates"].items():
        L.append(f"| {r} | " + " | ".join(("certified" if per[p]["certified"] else "no") + f" ({f(per[p]['mean_drop'], 3, True)})" for p in D.CLOUD_POLICIES_TESTED) + " |")
    return "\n".join(L) + "\n"


# ---- demo ----------------------------------------------------------------------------------------------

def cmd_demo(args) -> Path:
    """Every stage on the menu study's demo data with stub models: a plumbing check, never a result."""
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=True)
    menu_dir = R.cmd_demo(argparse.Namespace(out_root=str(root / "menu"))).parent
    remotes = ("qwen2.5-7b", "qwen2.5-14b")
    run_dir = cmd_init(argparse.Namespace(menu_run=menu_dir, lock=root / "menu" / "demo_lock.json", dry_run=True, local="llama3.2-1b",
                                          remotes=remotes, calibration=20, test=10, out_root=root / "runs"))
    common = dict(run_dir=run_dir, shard="0/1", model_path=None, batch_size=8, awq_loader="transformers")
    for stage in ("p0_local", "p3_rewrite"):
        cmd_stage(argparse.Namespace(stage=stage, remote=None, **common))
    for r in remotes:
        for stage in ("p3_answer", "p4_plan", "p4_execute", "p4_aggregate"):
            cmd_stage(argparse.Namespace(stage=stage, remote=r, **common))
    return cmd_analyze(argparse.Namespace(run_dir=run_dir))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Delegation study (docs/prereg_delegation.md).")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--menu-run", type=Path, required=True)
    i.add_argument("--lock", type=Path, default=M.MENU_LOCK)
    i.add_argument("--local", default=D.LOCAL, choices=sorted(M.READERS))
    i.add_argument("--remotes", nargs="+", default=list(D.REMOTES), choices=sorted(M.READERS))
    i.add_argument("--calibration", type=int, default=D.PER_TYPE["calibration"], help="patients per question type")
    i.add_argument("--test", type=int, default=D.PER_TYPE["test"])
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--out-root", type=Path, default=OUT_ROOT)
    s = sub.add_parser("stage")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--stage", required=True, choices=sorted(STAGES))
    s.add_argument("--remote", choices=sorted(M.READERS))
    s.add_argument("--shard", default="0/1")
    s.add_argument("--model-path")
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="autoawq", help="AWQ models only (32B ran with autoawq)")
    a = sub.add_parser("analyze"); a.add_argument("--run-dir", type=Path, required=True)
    d = sub.add_parser("demo"); d.add_argument("--out-root", default="/tmp/deleg_demo")
    args = p.parse_args(argv)
    if args.cmd == "stage" and STAGES[args.stage][1] and not args.remote:
        p.error(f"{args.stage} needs --remote")
    {"init": cmd_init, "stage": cmd_stage, "analyze": cmd_analyze, "demo": cmd_demo}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

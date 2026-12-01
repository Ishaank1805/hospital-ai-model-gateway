#!/usr/bin/env python3
"""Calibrated minimization (Direction 3), pre-registered in docs/prereg_calibrated_minimization.md.

Three stages share one run directory under reports/calib/:

  score    Score every sentence of every note once with the PubMedBERT selector, build the context
           each grid threshold would send, and list the distinct (question, context) pairs to answer.
  sweep    Answer those pairs with the pinned reader. Shard with --shard K/N, one GPU per shard;
           re-running a shard resumes it.
  certify  Run Learn-then-Test on the calibration patients, pick the threshold that sends least
           among those certified, check it on the test patients and write the certificate.

  python scripts/calib_run.py score --calibration data/calibration_asclepius.jsonl --selector-checkpoint DIR
  python scripts/calib_run.py sweep --run-dir reports/calib/RUN --shard 0/4 [--reader-path SNAPSHOT]
  python scripts/calib_run.py certify --run-dir reports/calib/RUN
  python scripts/calib_run.py all --dry-run --calibration CAL.jsonl --test TEST.jsonl   # no models
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import random
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_common as K  # noqa: E402
import selqa_common as C  # noqa: E402

DEFAULT_OUT_ROOT = C.REPO_ROOT / "reports" / "calib"
USED_IDS = C.USED_IDS
IGNORED_DIRTY_PREFIXES = ("reports/calib/", "reports/selqa300/", "reports/selqa_fresh/", "logs/")


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def git_state() -> Dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=C.REPO_ROOT, capture_output=True, text=True, check=True).stdout
    try:
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain", "--untracked-files=all").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_paths": None}
    dirty = []
    for line in status:
        path = line[3:].strip().strip('"').split(" -> ")[-1]
        if path.startswith(IGNORED_DIRTY_PREFIXES) or "__pycache__/" in path or path.endswith(".pyc"):
            continue
        dirty.append(path)
    return {"commit": commit, "dirty_paths": dirty}


def require_clean(git: Dict, allow_dirty: bool, dry_run: bool) -> None:
    if not dry_run and git["dirty_paths"] and not allow_dirty:
        raise SystemExit("uncommitted changes:\n  " + "\n  ".join(git["dirty_paths"][:20]) +
                         "\nCommit code, data and pre-registration first, or pass --allow-dirty "
                         "(the certificate is then marked not valid).")


def write_jsonl_atomic(path: Path, rows: Sequence[dict]) -> None:
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(path)


# ---- models ----------------------------------------------------------------------------------------

class StubScorer:
    """Dry runs only: a sentence's score is its word overlap with the question, plus a fixed jitter."""

    def select_evidence(self, note, question, task, threshold, fallback_to_full_note, max_sentences,
                        min_fallback_score):
        q_words = set(re.findall(r"\w+", question.lower()))
        sentences = C.split_sentences(note)
        scores = []
        for s, e, text in sentences:
            words = set(re.findall(r"\w+", text.lower()))
            jitter = int(hashlib.sha256(text.encode()).hexdigest()[:4], 16) / 65535
            scores.append(round(min(1.0, 0.6 * len(q_words & words) / max(1, len(q_words)) + 0.4 * jitter), 4))
        return {"selected_spans": [(s, e) for s, e, _ in sentences], "selected_sentence_scores": scores}


def load_tokenizer_counter(reader_path: Optional[Path]):
    from transformers import AutoTokenizer

    if reader_path is not None:
        if reader_path.name != C.READER_REVISION:
            raise SystemExit(f"--reader-path must be the snapshot folder named {C.READER_REVISION}")
        tok = AutoTokenizer.from_pretrained(str(reader_path), local_files_only=True)
    else:
        tok = AutoTokenizer.from_pretrained(C.READER_ID, revision=C.READER_REVISION)
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


# ---- score -----------------------------------------------------------------------------------------

def load_role(path: Path, role: str, limit: Optional[int]) -> List[dict]:
    records = C.load_records(path)[:limit] if limit else C.load_records(path)
    for r in records:
        r["role"] = role
    return records


def check_disjoint(calibration: Sequence[dict], test: Sequence[dict], dry_run: bool, test_set: str = "original") -> Dict:
    cal_ids = {r["patient_id"] for r in calibration}
    overlap = cal_ids & {r["patient_id"] for r in test}
    if overlap:
        raise SystemExit(f"{len(overlap)} calibration patients are also test patients (first: {sorted(overlap)[:3]})")
    info = {"used_ids_file": None, "overlap_with_used": None}
    if USED_IDS.exists():
        used = set(USED_IDS.read_text().split())
        hit = cal_ids & used
        test_hit = {r["patient_id"] for r in test} & used if test_set == "fresh" else set()
        info = {"used_ids_file": C.sha256_file(USED_IDS), "overlap_with_used": len(hit),
                "test_overlap_with_used": len(test_hit)}
        if hit and not dry_run:
            raise SystemExit(f"{len(hit)} calibration patients were used to train or select the selector "
                             f"(first: {sorted(hit)[:3]}); rebuild the set with scripts/calib_build_set.py")
        if test_hit and not dry_run:
            raise SystemExit(f"{len(test_hit)} fresh test patients were used to train or select the selector")
    elif not dry_run:
        raise SystemExit(f"missing {USED_IDS}: run scripts/calib_import.sh first")
    return info


def cmd_score(args) -> Path:
    import selqa_run

    git = git_state()
    require_clean(git, args.allow_dirty, args.dry_run)
    pinned = C.pinned_test_set(args.test_set) if (not args.dry_run or args.test_set == "fresh") else C.pinned_test_set("original")
    if args.test is None:
        args.test = Path(pinned["path"])
    if args.calibration is None:
        if args.test_set != "fresh":
            raise SystemExit("--calibration is required unless --test-set fresh, which takes it from the lock file")
        args.calibration = Path(C.fresh_calibration()["path"])
    if args.test_set == "fresh" and not args.dry_run:
        expected = C.fresh_calibration()["sha256"]
        if C.sha256_file(args.calibration) != expected:
            raise SystemExit(f"{args.calibration} is not the fresh calibration set pinned in {C.FRESH_LOCK.name}")
    calibration = load_role(args.calibration, "calibration", args.limit)
    test = load_role(args.test, "test", args.limit)
    test_sha = C.sha256_file(args.test)
    if not args.dry_run and test_sha != pinned["sha256"]:
        raise SystemExit(f"{args.test} is not the pinned {args.test_set} test set (SHA-256 {test_sha})")
    disjoint = check_disjoint(calibration, test, args.dry_run, args.test_set)

    if args.dry_run:
        scorer, count_tokens = StubScorer(), (lambda text: len(text.split()))
        selector_identity = {"stub": True, "variant": args.selector}
    else:
        selector_identity = selqa_run.check_selector_checkpoint(args.selector_checkpoint, args.allow_checkpoint_mismatch,
                                                                args.selector)
        scorer = selqa_run.load_selector(args.selector_checkpoint)
        count_tokens = load_tokenizer_counter(args.reader_path)

    identity = json.loads(json.dumps({
        "experiment": "calibrated-minimization", "prereg": "docs/prereg_calibrated_minimization.md",
        "git_commit": git["commit"], "dry_run": args.dry_run, "limit": args.limit,
        "data": {"calibration": {"path": str(args.calibration), "sha256": C.sha256_file(args.calibration),
                                 "patients": len(calibration)},
                 "test": {"test_set": args.test_set, "path": str(args.test), "sha256": test_sha, "patients": len(test)},
                 "disjoint": disjoint},
        "selector": selector_identity,
        "reader": {"id": "stub" if args.dry_run else C.READER_ID,
                   "revision": None if args.dry_run else C.READER_REVISION,
                   "max_new_tokens": C.MAX_NEW_TOKENS},
        "settings": {"grid": list(K.GRID), "delta": K.DELTA, "risks": K.RISKS, "certificates": K.CERTIFICATES,
                     "degradation_drop": K.DEGRADATION_DROP, "shuffle_seed": K.SHUFFLE_SEED},
    }))
    tag = "dryrun" if args.dry_run else ("smoke" if args.limit else "full")
    suffix = "" if args.selector == "original" else f"-{args.selector}"
    run_dir = args.out_root / f"{now_utc()}-{(git['commit'] or 'nogit')[:7]}-{tag}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": now_utc()})
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "score", "started_utc": now_utc(), "host": socket.gethostname(),
                                               "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                               "python": platform.python_version(), "dirty_paths": git["dirty_paths"]})

    patients, plan, jobs = [], [], {}
    for n, rec in enumerate(calibration + test, 1):
        note, question = rec["note"], rec["question"]
        sel = scorer.select_evidence(note, question, task=rec.get("task", "QA"), threshold=0.0,
                                     fallback_to_full_note=False, max_sentences=10 ** 9, min_fallback_score=0.0)
        spans = [list(map(int, s)) for s in sel["selected_spans"]]
        scores = [float(s) for s in sel["selected_sentence_scores"]]
        if len(spans) != len(scores):
            raise SystemExit(f"patient {rec['patient_id']}: {len(spans)} spans but {len(scores)} scores")
        safety = K.safety_sentences(note, spans)
        note_tokens = count_tokens(note)
        patients.append({"role": rec["role"], "index": rec["index"], "patient_id": rec["patient_id"],
                         "task": rec.get("task", "QA"), "gold_answer": rec["answer"], "spans": spans,
                         "scores": scores, "safety_sentences": safety, "note_tokens": note_tokens})

        def add(tau, context, kept):
            key = K.job_key(question, context)
            jobs.setdefault(key, {"key": key, "question": question, "context": context})
            tokens = count_tokens(context)
            plan.append({"role": rec["role"], "patient_id": rec["patient_id"], "tau": tau, "key": key,
                         "context_tokens": tokens, "disclosure": round(tokens / max(1, note_tokens), 4),
                         "n_sentences": len(kept), "safety_total": len(safety),
                         "safety_kept": sum(1 for i in kept if i in safety)})

        add(None, note, list(range(len(spans))))
        for tau in K.GRID:
            context, kept = K.context_at(note, spans, scores, tau)
            add(tau, context, kept)
        if n % 100 == 0 or n == len(calibration) + len(test):
            print(f"scored {n}/{len(calibration) + len(test)} patients, {len(jobs)} distinct contexts so far", flush=True)

    write_jsonl_atomic(run_dir / "patients.jsonl", patients)
    write_jsonl_atomic(run_dir / "plan.jsonl", plan)
    write_jsonl_atomic(run_dir / "jobs.jsonl", sorted(jobs.values(), key=lambda j: j["key"]))
    print(f"RUN_DIR={run_dir}\n{len(plan)} (patient, threshold) contexts, {len(jobs)} distinct to answer", flush=True)
    return run_dir


# ---- sweep -----------------------------------------------------------------------------------------

def parse_shard(text: str):
    k, n = (int(v) for v in text.split("/"))
    if not 0 <= k < n:
        raise SystemExit(f"--shard {text}: need 0 <= K < N")
    return k, n


def cmd_sweep(args) -> None:
    import selqa_run

    run_dir = args.run_dir
    identity = json.loads((run_dir / "manifest.json").read_text())["identity"]
    dry_run = identity["dry_run"]
    git = git_state()
    require_clean(git, args.allow_dirty, dry_run)
    if not dry_run and git["commit"] != identity["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was scored at {identity['git_commit']}")
    k, n = parse_shard(args.shard)
    jobs = [j for j in C.read_jsonl(run_dir / "jobs.jsonl") if int(j["key"][:8], 16) % n == k]
    out = run_dir / f"answers.shard{k}of{n}.jsonl"
    done = {r["key"] for r in C.read_jsonl(out)}
    todo = [j for j in jobs if j["key"] not in done]
    reader = selqa_run.StubReader() if dry_run else selqa_run.QwenReader(args.reader_path)
    if not dry_run and reader.identity["revision"] != identity["reader"]["revision"]:
        raise SystemExit("reader revision differs from the run's manifest")
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": f"sweep {k}/{n}", "started_utc": now_utc(),
                                               "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                               "dirty_paths": git["dirty_paths"], **reader.environment})
    print(f"shard {k}/{n}: {len(jobs)} contexts, {len(done)} done, {len(todo)} to go", flush=True)
    start = time.time()
    for i, job in enumerate(todo, 1):
        res = reader.answer(job["context"], job["question"])
        C.append_jsonl(out, {"key": job["key"], "answer": res["answer"], "output_tokens": res["output_tokens"],
                             "hit_limit": res["output_tokens"] >= C.MAX_NEW_TOKENS,
                             "generation_ms": res["generation_ms"]})
        if i % 100 == 0 or i == len(todo):
            left = (time.time() - start) / i * (len(todo) - i) / 60
            print(f"shard {k}/{n}: {len(done) + i}/{len(jobs)}, about {left:.0f} min left", flush=True)


# ---- certify ---------------------------------------------------------------------------------------

def load_answers(run_dir: Path) -> Dict[str, str]:
    answers: Dict[str, str] = {}
    for path in sorted(run_dir.glob("answers.shard*.jsonl")):
        for row in C.read_jsonl(path):
            if row["key"] in answers and answers[row["key"]] != row["answer"]:
                raise SystemExit(f"context {row['key'][:12]} has two different answers across shards")
            answers[row["key"]] = row["answer"]
    return answers


def loss_tables(run_dir: Path, answers: Dict[str, str]):
    patients = C.read_jsonl(run_dir / "patients.jsonl")
    plan = C.read_jsonl(run_dir / "plan.jsonl")
    gold = {(p["role"], p["patient_id"]): p["gold_answer"] for p in patients}
    cell: Dict[tuple, dict] = {}
    for row in plan:
        cell[(row["role"], row["patient_id"], row["tau"])] = row
    tables = {}
    for role in ("calibration", "test"):
        ids = [p["patient_id"] for p in sorted((p for p in patients if p["role"] == role), key=lambda p: p["index"])]
        if role == "calibration":
            random.Random(K.SHUFFLE_SEED).shuffle(ids)  # the betting p-value reads patients in this fixed order
        rows = []
        for pid in ids:
            full = cell[(role, pid, None)]
            f1_full = C.squad_f1(answers[full["key"]], gold[(role, pid)])
            per_tau = []
            for tau in K.GRID:
                c = cell[(role, pid, tau)]
                f1 = C.squad_f1(answers[c["key"]], gold[(role, pid)])
                per_tau.append({"f1": f1, "disclosure": c["disclosure"],
                                "losses": {r: K.unit_loss(r, f1_full, f1, c["safety_total"], c["safety_kept"])
                                           for r in K.RISKS}})
            rows.append({"patient_id": pid, "f1_full": f1_full, "per_tau": per_tau})
        tables[role] = rows
    return tables



# ---- are calibration and test patients drawn alike? ------------------------------------------------

def _resolve(path: Optional[str]) -> Optional[Path]:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else C.REPO_ROOT / p


def _load_pinned(path: Optional[str], sha: str, fallback: Optional[Path] = None) -> Optional[List[dict]]:
    for candidate in (_resolve(path), fallback):
        if candidate is not None and candidate.exists() and C.sha256_file(candidate) == sha:
            return C.load_records(candidate)
    return None


def exchangeability(identity: Dict) -> Dict:
    import calib_build_set as B

    cal_info, test_info = identity["data"]["calibration"], identity["data"]["test"]
    cal = _load_pinned(cal_info.get("path"), cal_info["sha256"])
    test = _load_pinned(test_info.get("path"), test_info["sha256"], fallback=C.DEFAULT_DATA)
    if cal is None or test is None:
        return {"available": False, "warnings": ["the calibration or test file is not available to compare"]}
    if identity.get("limit"):
        cal, test = cal[:identity["limit"]], test[:identity["limit"]]
    tasks = sorted({r["task"] for r in cal} | {r["task"] for r in test})
    share = lambda rs, t: sum(r["task"] == t for r in rs) / len(rs)
    ids = lambda rs: sorted(int(r["patient_id"]) for r in rs)
    cal_ids, test_ids = ids(cal), ids(test)
    within = lambda xs, ref: sum(ref[0] <= x <= ref[-1] for x in xs) / len(xs)
    out = {"available": True, "patients": {"calibration": len(cal), "test": len(test)},
           "task_share": {t: {"calibration": share(cal, t), "test": share(test, t)} for t in tasks},
           "note_chars_q10_q50_q90": {"calibration": B.quantiles([len(r["note"]) for r in cal]),
                                      "test": B.quantiles([len(r["note"]) for r in test])},
           "note_chars_ks": B.ks_two_sample([len(r["note"]) for r in cal], [len(r["note"]) for r in test]),
           "patient_ids": {"calibration": [cal_ids[0], cal_ids[len(cal_ids) // 2], cal_ids[-1]],
                           "test": [test_ids[0], test_ids[len(test_ids) // 2], test_ids[-1]]},
           "within_other_id_range": {"calibration": within(cal_ids, test_ids), "test": within(test_ids, cal_ids)},
           "alignment_pass_rate": None}
    if B.PREPARE_SCRIPT.exists():
        pipeline = B.load_original_pipeline()
        rate = lambda rs: sum(pipeline.extract_gold_spans(r["note"], r["question"], r["answer"],
                                                          min_recall=B.ORIGINAL_MIN_RECALL) is not None for r in rs) / len(rs)
        out["alignment_pass_rate"] = {"calibration": rate(cal), "test": rate(test)}
    warnings = []
    for t, v in out["task_share"].items():
        if abs(v["calibration"] - v["test"]) > 0.05:
            warnings.append(f"task mix differs ({t}: {v['calibration']:.0%} against {v['test']:.0%})")
    ks = out["note_chars_ks"]
    if ks["approx_p"] is not None and ks["approx_p"] < 0.05:
        warnings.append(f"note lengths differ (KS {ks['statistic']}, p about {ks['approx_p']})")
    w = out["within_other_id_range"]
    if min(w.values()) < 0.5:
        warnings.append(f"patients come from different parts of the dataset (calibration IDs median "
                        f"{out['patient_ids']['calibration'][1]:,}, test IDs median {out['patient_ids']['test'][1]:,})")
    a = out["alignment_pass_rate"]
    if a and abs(a["calibration"] - a["test"]) > 0.10:
        warnings.append(f"the original 80% answer-alignment filter passes {a['calibration']:.0%} of calibration "
                        f"patients but {a['test']:.0%} of test patients")
    out["warnings"] = warnings
    return out


def drop_by_band(tables: Dict, taus=(0.3, 0.5, 0.7)) -> List[Dict]:
    rows = []
    for _, _, label in C.ID_BANDS:
        row = {"band": label}
        for role in ("calibration", "test"):
            members = [r for r in tables[role] if C.id_band(r["patient_id"]) == label]
            row[role] = {"n": len(members), **{str(t): K.mean([r["f1_full"] - r["per_tau"][K.GRID.index(t)]["f1"]
                                                                for r in members]) for t in taus}}
        if row["calibration"]["n"] or row["test"]["n"]:
            rows.append(row)
    return rows

def verdict_blockers(identity: Dict, sessions: Sequence[dict], complete: bool) -> List[str]:
    reasons = []
    if identity["dry_run"]:
        reasons.append("dry run with stub models")
    if identity["limit"]:
        reasons.append(f"smoke test on {identity['limit']} patients per set")
    test_set = identity["data"]["test"].get("test_set", "original")
    try:
        pinned = C.pinned_test_set(test_set)
    except SystemExit:
        pinned = None
    if pinned is None or identity["data"]["test"]["sha256"] != pinned["sha256"]:
        reasons.append(f"not the pinned {test_set} test set")
    if not complete:
        reasons.append("incomplete sweep")
    if not identity["git_commit"]:
        reasons.append("not run from a git commit")
    if any(s.get("dirty_paths") for s in sessions):
        reasons.append("run from uncommitted code")
    if identity["data"]["disjoint"].get("overlap_with_used"):
        reasons.append("calibration patients overlap the selector's training data")
    return reasons


def certify_one(name: str, risks: Sequence[str], tables: Dict) -> Dict:
    cal = tables["calibration"]
    unit = {r: [[cell["losses"][r] for cell in row["per_tau"]] for row in cal] for r in risks}
    ltt = K.learn_then_test(unit, risks, K.DELTA, "fixed_sequence")
    disclosure = [K.mean([row["per_tau"][j]["disclosure"] for row in cal]) for j in range(len(K.GRID))]
    for j, entry in enumerate(ltt["table"]):
        entry["calibration_risk"] = {r: K.to_original(r, K.mean([row[j] for row in unit[r]])) for r in risks}
        entry["calibration_disclosure"] = disclosure[j]
    chosen = min(ltt["certified"], key=lambda j: (disclosure[j], -K.GRID[j])) if ltt["certified"] else None

    def on_test(j: int) -> Dict:
        out = {"tau": K.GRID[j], "risks": {}, "disclosure": K.mean([row["per_tau"][j]["disclosure"] for row in tables["test"]])}
        for r in risks:
            values = [K.to_original(r, row["per_tau"][j]["losses"][r]) for row in tables["test"]]
            low, high = K.bootstrap_ci(values)
            observed = K.mean(values)
            out["risks"][r] = {"observed": observed, "ci_low": low, "ci_high": high, "target": K.RISKS[r]["target"],
                               "within_target": observed <= K.RISKS[r]["target"]}
        return out

    return {"name": name, "risks": list(risks), "ltt": ltt, "chosen": chosen,
            "chosen_tau": None if chosen is None else K.GRID[chosen],
            "test_at_chosen": None if chosen is None else on_test(chosen),
            "test_at_certified": [on_test(j) for j in ltt["certified"]]}


def render(result: Dict) -> str:
    ident = result["identity"]
    lines = [f"# Minimization certificate: {result['run']}", "", f"**{result['status']}**", "",
             f"Selector `{ident['selector'].get('variant', 'original')}`, weights "
             f"`{next(iter(ident['selector'].get('weights_sha256', {'stub': 'stub'}).values()))[:12]}`, "
             f"reader `{ident['reader']['id']}`, commit `{(ident['git_commit'] or 'none')[:7]}`. "
             f"Calibration: {ident['data']['calibration']['patients']} patients (`{ident['data']['calibration']['sha256'][:12]}`); "
             f"test: {ident['data']['test']['patients']} patients. Confidence 1 \u2212 \u03b4 = {1 - K.DELTA:.2f}, "
             f"Learn-then-Test with fixed-sequence testing from the most conservative threshold.", ""]
    alike = result.get("exchangeability") or {}
    if alike.get("available"):
        lines += ["## Are calibration and test patients drawn alike?", "",
                  "The guarantee carries over only to patients drawn like the calibration patients.", "",
                  "| Measure | Calibration | Test |", "|---|---|---|",
                  f"| Patients | {alike['patients']['calibration']} | {alike['patients']['test']} |"]
        for t, v in alike["task_share"].items():
            lines.append(f"| Share {t} | {v['calibration']:.0%} | {v['test']:.0%} |")
        q = alike["note_chars_q10_q50_q90"]
        lines.append(f"| Note characters, 10th/50th/90th percentile | {' / '.join(map(str, q['calibration']))} | "
                     f"{' / '.join(map(str, q['test']))} |")
        pid = alike["patient_ids"]
        lines.append(f"| Patient IDs, min/median/max | {' / '.join(f'{x:,}' for x in pid['calibration'])} | "
                     f"{' / '.join(f'{x:,}' for x in pid['test'])} |")
        w = alike["within_other_id_range"]
        lines.append(f"| Inside the other set's ID range | {w['calibration']:.0%} | {w['test']:.0%} |")
        if alike["alignment_pass_rate"]:
            a = alike["alignment_pass_rate"]
            lines.append(f"| Pass the original 80% answer-alignment filter | {a['calibration']:.0%} | {a['test']:.0%} |")
        ks = alike["note_chars_ks"]
        lines += ["", f"Note-length KS statistic {ks['statistic']} (p about {ks['approx_p']}).", ""]
    if alike.get("warnings"):
        lines += ["**Differences found:**", ""] + [f"- {w}" for w in alike["warnings"]] + [""]
    bands = result.get("drop_by_id_band") or []
    if bands:
        lines += ["## F1 lost against the full note, by patient-ID band (descriptive)", "",
                  "| Band | Calibration n | at 0.3 | at 0.5 | at 0.7 | Test n | at 0.3 | at 0.5 | at 0.7 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        fmt = lambda v: "–" if v is None else f"{v:+.3f}"
        for b in bands:
            c, t = b["calibration"], b["test"]
            lines.append(f"| {b['band']} | {c['n']} | {fmt(c['0.3'])} | {fmt(c['0.5'])} | {fmt(c['0.7'])} | "
                         f"{t['n']} | {fmt(t['0.3'])} | {fmt(t['0.5'])} | {fmt(t['0.7'])} |")
        lines.append("")
    for cert in result["certificates"]:
        lines += [f"## {cert['name'].capitalize()} certificate", ""]
        if cert["chosen"] is None:
            lines += ["No threshold on the grid was certified for every risk. The rule falls back to sending the full note.", ""]
        else:
            lines += [f"Chosen threshold: **{cert['chosen_tau']:.1f}**, the certified threshold that sends least. "
                      f"With probability at least {1 - K.DELTA:.2f} over the draw of the calibration patients, on new patients "
                      "drawn the same way:", ""]
            for r in cert["risks"]:
                lines.append(f"- {K.RISKS[r]['label']} is at most {K.RISKS[r]['target']}")
            lines.append("")
        lines += ["| Threshold | Share of note sent | " + " | ".join(f"{r} (calibration) | p" for r in cert["risks"]) + " | Certified |",
                  "|---:|---:|" + "---:|---:|" * len(cert["risks"]) + "---|"]
        for e in cert["ltt"]["table"]:
            cells = []
            for r in cert["risks"]:
                cells += [f"{e['calibration_risk'][r]:+.3f}" if K.RISKS[r]["signed"] else f"{e['calibration_risk'][r]:.3f}",
                          f"{e['p'][r]:.2g}"]
            lines.append(f"| {e['tau']:.1f} | {e['calibration_disclosure']:.2f} | " + " | ".join(cells) +
                         f" | {'yes' if e['certified'] else 'no'} |")
        if cert["test_at_chosen"]:
            t = cert["test_at_chosen"]
            lines += ["", f"Check on the {ident['data']['test']['patients']} test patients at threshold {t['tau']:.1f} "
                      f"(share of note sent {t['disclosure']:.2f}):", "",
                      "| Risk | Target | Observed | 95% CI | Within target |", "|---|---:|---:|---|---|"]
            for r, v in t["risks"].items():
                lines.append(f"| {K.RISKS[r]['label']} | {v['target']} | {v['observed']:.3f} | "
                             f"{v['ci_low']:.3f} to {v['ci_high']:.3f} | {'yes' if v['within_target'] else 'no'} |")
            lines += ["", "One test set can exceed a target by chance even when the guarantee holds; the guarantee is "
                      "about the expected risk, at the stated confidence."]
            if alike.get("warnings"):
                lines += ["", "Calibration and test patients differ (see above), so this check is outside the guarantee."]
        lines.append("")
    lines += ["## Assumptions", "",
              "- Calibration and future patients are exchangeable: drawn the same way. The guarantee does not cover "
              "notes of another kind (another hospital, another language) until recalibrated on them.",
              "- The safety risk uses a lexicon proxy for safety sentences, not Direction 1's tagger.",
              "- Answer quality is SQuAD token F1 against the dataset's reference answer.", ""]
    return "\n".join(lines)


def cmd_certify(args) -> Path:
    run_dir = args.run_dir
    identity = json.loads((run_dir / "manifest.json").read_text())["identity"]
    sessions = C.read_jsonl(run_dir / "sessions.jsonl")
    answers = load_answers(run_dir)
    needed = {j["key"] for j in C.read_jsonl(run_dir / "jobs.jsonl")}
    missing = needed - set(answers)
    if missing:
        raise SystemExit(f"{len(missing)} of {len(needed)} contexts have no answer yet; finish the sweep shards first")
    tables = loss_tables(run_dir, answers)
    blockers = verdict_blockers(identity, sessions, complete=True)
    alike = exchangeability(identity)
    if blockers:
        status = "NOT VALID: " + "; ".join(blockers)
    elif alike["warnings"]:
        status = ("VALID ONLY FOR PATIENTS DRAWN LIKE THE CALIBRATION SET: calibration and test patients differ, "
                  "so the test check is outside the guarantee")
    else:
        status = "VALID CERTIFICATE"
    result = {"run": run_dir.name, "generated_utc": now_utc(), "identity": identity, "blockers": blockers,
              "status": status, "exchangeability": alike, "drop_by_id_band": drop_by_band(tables),
              "certificates": [certify_one(name, risks, tables) for name, risks in K.CERTIFICATES.items()]}
    md, js = run_dir / "certificate.md", run_dir / "certificate.json"
    if md.exists() or js.exists():
        md, js = run_dir / f"certificate-{result['generated_utc']}.md", run_dir / f"certificate-{result['generated_utc']}.json"
    C.write_json_new(js, result)
    with open(md, "x", encoding="utf-8") as f:
        f.write(render(result))
    print(f"CERTIFICATE={md}", flush=True)
    return md


# ---- CLI -------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Calibrated minimization (Direction 3).")
    sub = p.add_subparsers(dest="stage", required=True)

    def score_args(sp):
        sp.add_argument("--test-set", choices=C.TEST_SETS, default="original")
        sp.add_argument("--calibration", type=Path, help="required unless --test-set fresh")
        sp.add_argument("--test", type=Path, help="defaults to the chosen test set's file")
        sp.add_argument("--selector", choices=C.SELECTORS, default="original")
        sp.add_argument("--selector-checkpoint", type=Path)
        sp.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
        sp.add_argument("--limit", type=int, help="first N patients of each set: a smoke test, never a certificate")
        sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--allow-checkpoint-mismatch", action="store_true")

    for name in ("score", "sweep", "certify", "all"):
        sp = sub.add_parser(name)
        if name in ("score", "all"):
            score_args(sp)
        if name in ("sweep", "certify"):
            sp.add_argument("--run-dir", type=Path, required=True)
        if name in ("sweep", "all", "score"):
            sp.add_argument("--reader-path", type=Path)
        if name == "sweep":
            sp.add_argument("--shard", default="0/1")
        sp.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)

    if args.stage == "score":
        cmd_score(args)
    elif args.stage == "sweep":
        cmd_sweep(args)
    elif args.stage == "certify":
        cmd_certify(args)
    else:
        if not args.dry_run and args.selector_checkpoint is None:
            raise SystemExit("--selector-checkpoint is required")
        run_dir = cmd_score(args)
        args.run_dir, args.shard = run_dir, "0/1"
        cmd_sweep(args)
        cmd_certify(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

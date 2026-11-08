#!/usr/bin/env python3
"""The disclosure-menu study, start to finish (docs/prereg_menu.md). One run directory under
reports/menu/ holds everything, and each stage reads what the previous one wrote.

  score     Score every sentence of every note once with the selector and build the context each cut
            would send (the whole note, then thresholds 0.1-0.9), for the calibration, test and shift
            sets; list the distinct (question, context) pairs to answer, plus the remove-one-sentence
            contexts for the mechanism analysis.
  answer    One reader answers every pair. Shard with --shard K/N; re-running a shard resumes it.
  analyze   Step 1 (how much of the record each reader needs, per question type), Step 2 (the
            capability-grounding crossover test and the sentence-level mechanism).
  menu      Step 3: certify every (reader, cut) per question type, pick the menu, and compare it on the
            test set with the policies hospitals use today. Writes the frozen menu.json.
  validate  Step 4: the frozen menu on the shifted population, with a check that flags the shift.

  python scripts/menu_run.py score --selector-checkpoint DIR [--reader-path QWEN3B_SNAPSHOT]
  python scripts/menu_run.py answer --run-dir RUN --reader qwen2.5-7b --shard 0/1
  python scripts/menu_run.py analyze --run-dir RUN
  python scripts/menu_run.py answer --run-dir RUN --reader gpt-oss-120b      # Step 3 reference, needs GROQ_API_KEY
  python scripts/menu_run.py menu --run-dir RUN [--reference qwen2.5-32b-awq] [--local qwen2.5-7b,llama3.1-8b]
  python scripts/menu_run.py validate --run-dir RUN
  python scripts/menu_run.py demo     # the whole pipeline on synthetic notes with stub models
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_build_set as B  # noqa: E402
import calib_common as K  # noqa: E402
import menu_common as M  # noqa: E402
import selqa_common as C  # noqa: E402

OUT_ROOT = C.REPO_ROOT / "reports" / "menu"
ROLES = ("calibration", "test", "shift")
IGNORED_DIRTY = ("reports/", "logs/")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def git_state() -> Dict:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.REPO_ROOT, capture_output=True, text=True, check=True).stdout
    try:
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain", "--untracked-files=all").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_paths": None}
    dirty = [line[3:].strip().strip('"').split(" -> ")[-1] for line in status]
    dirty = [p for p in dirty if not p.startswith(IGNORED_DIRTY) and "__pycache__/" not in p and not p.endswith(".pyc")]
    return {"commit": commit, "dirty_paths": dirty}


def require_clean(git: Dict, dry_run: bool) -> None:
    if not dry_run and git["dirty_paths"]:
        raise SystemExit("uncommitted changes:\n  " + "\n  ".join(git["dirty_paths"][:20]) +
                         "\nCommit code, data and pre-registration before running.")


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    partial.replace(path)


def write_report(run_dir: Path, stem: str, obj: Dict, markdown: str) -> Path:
    js, md = run_dir / f"{stem}.json", run_dir / f"{stem}.md"
    if js.exists() or md.exists():
        js, md = run_dir / f"{stem}-{obj['generated_utc']}.json", run_dir / f"{stem}-{obj['generated_utc']}.md"
    C.write_json_new(js, obj)
    with open(md, "x", encoding="utf-8") as f:
        f.write(markdown)
    return md


def unique_path(path: Path) -> Path:
    """path, or path with -2, -3, ... before the suffix if it exists: results are never overwritten."""
    candidate, n = path, 2
    while candidate.exists() or candidate.with_suffix(".md").exists() or candidate.with_suffix(".json").exists():
        candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
        n += 1
    return candidate


def fmt(x: Optional[float], digits: int = 3, signed: bool = False) -> str:
    if x is None:
        return "\u2013"
    s = f"{abs(x):.{digits}f}" if signed else f"{x:.{digits}f}"
    return ((("\u2212" if x < 0 else "+") + s) if signed else s)


# ---- score -----------------------------------------------------------------------------------------

class StubScorer:
    def select_evidence(self, note, question, task, threshold, fallback_to_full_note, max_sentences, min_fallback_score):
        import hashlib
        q = set(re.findall(r"\w+", question.lower()))
        sents = C.split_sentences(note)
        scores = []
        for _, _, text in sents:
            w = set(re.findall(r"\w+", text.lower()))
            jitter = int(hashlib.sha256(text.encode()).hexdigest()[:4], 16) / 65535
            scores.append(round(min(1.0, 0.6 * len(q & w) / max(1, len(q)) + 0.4 * jitter), 4))
        return {"selected_spans": [(s, e) for s, e, _ in sents], "selected_sentence_scores": scores}


def load_sets(lock_path: Path, dry_run: bool, limit: Optional[int]) -> Tuple[Dict[str, List[dict]], Dict]:
    if not lock_path.exists():
        raise SystemExit(f"missing {lock_path}: build the sets with scripts/menu_build_sets.py --lock")
    lock = json.loads(lock_path.read_text())
    sets, info = {}, {}
    for role in ROLES:
        entry = lock["sets"][role]
        path = Path(entry["path"]) if Path(entry["path"]).is_absolute() else C.REPO_ROOT / entry["path"]
        actual = C.sha256_file(path)
        if actual != entry["sha256"] and not dry_run:
            raise SystemExit(f"{path} has SHA-256 {actual}, not the pinned {entry['sha256']}")
        recs = C.load_records(path)
        sets[role] = recs[:limit] if limit else recs
        info[role] = {"path": entry["path"], "sha256": actual, "patients": len(sets[role])}
    return sets, {"lock_sha256": C.sha256_file(lock_path), "sets": info}


def cmd_score(args) -> Path:
    import calib_run
    import selqa_run

    git = git_state()
    require_clean(git, args.dry_run)
    sets, data_identity = load_sets(args.lock, args.dry_run, args.limit)
    if args.dry_run:
        scorer, count_tokens = StubScorer(), (lambda t: len(t.split()))
        selector_identity = {"stub": True, "variant": args.selector}
    else:
        selector_identity = selqa_run.check_selector_checkpoint(args.selector_checkpoint, False, args.selector)
        scorer = selqa_run.load_selector(args.selector_checkpoint)
        count_tokens = calib_run.load_tokenizer_counter(args.reader_path)

    identity = json.loads(json.dumps({
        "experiment": "disclosure-menu", "prereg": "docs/prereg_menu.md", "git_commit": git["commit"],
        "dry_run": args.dry_run, "limit": args.limit, "engine": args.engine, "data": data_identity,
        "selector": selector_identity, "disclosure_tokenizer": "stub" if args.dry_run else f"{C.READER_ID}@{C.READER_REVISION}",
        "settings": {"grid": [M.tau_label(t) for t in M.GRID], "fixed_cuts": list(M.FIXED_CUTS),
                     "quality_target": M.QUALITY_TARGET, "degradation_drop": M.DEGRADATION_DROP,
                     "degradation_target": M.DEGRADATION_TARGET, "necessity_drop": M.NECESSITY_DROP,
                     "delta": M.DELTA, "seed": M.SEED, "loo_patients": args.loo_patients,
                     "max_new_tokens": C.MAX_NEW_TOKENS},
    }))
    tag = "dryrun" if args.dry_run else ("smoke" if args.limit else "full")
    run_dir = args.out_root / f"{now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": now()})

    patients, plan, jobs = [], [], {}
    loo_rows, loo_jobs = [], {}
    loo_pick = set()
    by_type = collections.defaultdict(list)
    for rec in sets["calibration"]:
        by_type[rec["qtype"]].append(rec["patient_id"])
    per_type = math.ceil(args.loo_patients / max(1, len(by_type)))
    for q in sorted(by_type):
        loo_pick |= set(by_type[q][:per_type])

    total = sum(len(v) for v in sets.values())
    done = 0
    for role in ROLES:
        for rec in sets[role]:
            done += 1
            note, question = rec["note"], rec["question"]
            sel = scorer.select_evidence(note, question, task=rec["task"], threshold=0.0, fallback_to_full_note=False,
                                         max_sentences=10 ** 9, min_fallback_score=0.0)
            spans = [list(map(int, s)) for s in sel["selected_spans"]]
            scores = [float(s) for s in sel["selected_sentence_scores"]]
            safety = K.safety_sentences(note, spans)
            note_tokens = count_tokens(note)
            patients.append({"role": role, "index": rec["index"], "patient_id": rec["patient_id"], "qtype": rec["qtype"],
                             "task": rec["task"], "gold": rec["answer"], "grounding": rec.get("grounding"),
                             "passes_original_filter": rec.get("passes_original_filter"), "spans": spans, "scores": scores,
                             "safety": safety, "note_tokens": note_tokens, "note_chars": len(note)})
            for tau in M.GRID:
                if tau is M.FULL:
                    context, kept = note, list(range(len(spans)))
                else:
                    context, kept = K.context_at(note, spans, scores, tau)
                key = K.job_key(question, context)
                jobs.setdefault(key, {"key": key, "question": question, "context": context})
                tokens = note_tokens if tau is M.FULL else count_tokens(context)
                plan.append({"role": role, "patient_id": rec["patient_id"], "cut": M.tau_label(tau), "key": key,
                             "tokens": tokens, "share": round(tokens / max(1, note_tokens), 4),
                             "safety_total": len(safety), "safety_kept": sum(1 for i in kept if i in safety)})
            if role == "calibration" and rec["patient_id"] in loo_pick:
                for i, (s, e) in enumerate(spans):
                    context = (note[:s] + note[e:]).strip()
                    key = K.job_key(question, context)
                    loo_jobs.setdefault(key, {"key": key, "question": question, "context": context})
                    loo_rows.append({"patient_id": rec["patient_id"], "sentence": i, "key": key, "score": scores[i]})
            if done % 200 == 0 or done == total:
                print(f"scored {done}/{total} patients; {len(jobs)} distinct contexts", flush=True)

    write_jsonl(run_dir / "patients.jsonl", patients)
    write_jsonl(run_dir / "plan.jsonl", plan)
    write_jsonl(run_dir / "jobs.jsonl", sorted(jobs.values(), key=lambda j: j["key"]))
    write_jsonl(run_dir / "loo.jsonl", loo_rows)
    write_jsonl(run_dir / "loo_jobs.jsonl", sorted(loo_jobs.values(), key=lambda j: j["key"]))
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "score", "utc": now(), "host": socket.gethostname(),
                                               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "dirty_paths": git["dirty_paths"]})
    print(f"RUN_DIR={run_dir}\n{len(plan)} contexts, {len(jobs)} distinct; {len(loo_jobs)} remove-one-sentence contexts", flush=True)
    return run_dir


# ---- answer ----------------------------------------------------------------------------------------

def cmd_answer(args) -> None:
    run_dir = args.run_dir
    identity = json.loads((run_dir / "manifest.json").read_text())["identity"]
    dry = identity["dry_run"]
    git = git_state()
    require_clean(git, dry)
    if not dry and git["commit"] != identity["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was scored at {identity['git_commit']}")
    k, n = (int(v) for v in args.shard.split("/"))
    hosted = M.READERS[args.reader].get("hosted", False)
    scope = getattr(args, "scope", None) or ("reference" if hosted else "all")
    jobs = C.read_jsonl(run_dir / "jobs.jsonl")
    if scope == "reference":
        wanted = {r["key"] for r in C.read_jsonl(run_dir / "plan.jsonl") if (r["role"], r["cut"]) in M.REFERENCE_SCOPE}
        jobs = [j for j in jobs if j["key"] in wanted]
    include_loo = (args.loo if args.loo is not None else args.reader in M.MECHANISM_READERS) and not hosted
    if include_loo:
        jobs += C.read_jsonl(run_dir / "loo_jobs.jsonl")
    mine = [j for j in jobs if int(j["key"][:8], 16) % n == k]
    out_dir = run_dir / "answers" / args.reader
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shard-{k}-of-{n}.jsonl"
    done = {r["key"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in mine if j["key"] not in done), key=lambda j: len(j["context"]))
    engine = M.make_engine(args.reader, identity["engine"], dry, args.model_path, args.batch_size, args.tensor_parallel,
                           getattr(args, "tokenizer_path", None), getattr(args, "requests_per_minute", 30),
                           getattr(args, "tokens_per_minute", 8000), getattr(args, "awq_loader", "transformers"))
    readers_dir = run_dir / "readers"
    readers_dir.mkdir(exist_ok=True)
    record = readers_dir / f"{args.reader}.json"
    if record.exists():
        stored = json.loads(record.read_text())
        if stored.get("revision") and engine.identity.get("revision") and stored["revision"] != engine.identity["revision"]:
            raise SystemExit(f"{args.reader}: this shard loads revision {engine.identity['revision']}, earlier shards "
                             f"used {stored['revision']}")
    else:
        C.write_json_new(record, {**engine.identity, "spec": M.READERS[args.reader], "first_shard_utc": now()})
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": f"answer {args.reader} {k}/{n}", "utc": now(),
                                               "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                               "dirty_paths": git["dirty_paths"], "engine": engine.identity})
    print(f"{args.reader} shard {k}/{n} ({scope} scope): {len(mine)} contexts, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        results = engine.answer_batch([(j["question"], j["context"]) for j in chunk])
        with open(out, "a", encoding="utf-8") as f:
            for j, res in zip(chunk, results):
                row = {"key": j["key"], "answer": res["answer"], "output_tokens": res["output_tokens"]}
                if res.get("finish_reason") is not None:
                    row["finish_reason"] = res["finish_reason"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"{args.reader} shard {k}/{n}: {len(done) + start + len(chunk)}/{len(mine)}", flush=True)


# ---- shared loading --------------------------------------------------------------------------------

class Run:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.manifest = json.loads((run_dir / "manifest.json").read_text())
        self.identity = self.manifest["identity"]
        self.patients = C.read_jsonl(run_dir / "patients.jsonl")
        self.by_patient = {(p["role"], p["patient_id"]): p for p in self.patients}
        self.plan = {(r["role"], r["patient_id"], r["cut"]): r for r in C.read_jsonl(run_dir / "plan.jsonl")}
        self.needed = {j["key"] for j in C.read_jsonl(run_dir / "jobs.jsonl")}
        self.loo = C.read_jsonl(run_dir / "loo.jsonl")
        self.loo_needed = {r["key"] for r in self.loo}
        self.sessions = C.read_jsonl(run_dir / "sessions.jsonl")
        self._answers: Dict[str, Dict[str, str]] = {}

    def answers(self, reader: str) -> Dict[str, str]:
        if reader not in self._answers:
            got: Dict[str, str] = {}
            for path in sorted((self.dir / "answers" / reader).glob("shard-*.jsonl")):
                for r in C.read_jsonl(path):
                    if r["key"] in got and got[r["key"]] != r["answer"]:
                        raise SystemExit(f"{reader}: two different answers for one context")
                    got[r["key"]] = r["answer"]
            self._answers[reader] = got
        return self._answers[reader]

    def readers(self) -> List[str]:
        root = self.dir / "answers"
        return sorted(d.name for d in root.iterdir() if d.is_dir()) if root.exists() else []

    def complete(self, reader: str) -> bool:
        return self.needed <= set(self.answers(reader))

    def has(self, reader: str, pairs: Sequence[Tuple[str, str]]) -> bool:
        """Whether the reader answered every patient's context for each (role, cut) pair."""
        got = set(self.answers(reader))
        return all(row["key"] in got for (role, pid, cut), row in self.plan.items() if (role, cut) in set(pairs))

    def table(self, reader: str, role: str, reference: Optional[str] = None, cuts: Optional[Sequence[str]] = None) -> List[Dict]:
        """Per patient: F1 at each cut (all by default); drop against this reader's own full note, or the reference's."""
        ans = self.answers(reader)
        ref = self.answers(reference) if reference else ans
        rows = []
        for p in sorted((p for p in self.patients if p["role"] == role), key=lambda p: p["index"]):
            base = C.squad_f1(ref[self.plan[(role, p["patient_id"], "full")]["key"]], p["gold"])
            per_cut = {}
            for label in (cuts or [M.tau_label(t) for t in M.GRID]):
                c = self.plan[(role, p["patient_id"], label)]
                f1 = C.squad_f1(ans[c["key"]], p["gold"])
                per_cut[label] = {"f1": f1, "drop": base - f1, "share": c["share"], "tokens": c["tokens"],
                                  "safety_total": c["safety_total"], "safety_kept": c["safety_kept"]}
            rows.append({"patient_id": p["patient_id"], "qtype": p["qtype"], "grounding": p["grounding"],
                         "base": base, "cuts": per_cut})
        return rows

    def blockers(self) -> List[str]:
        out = []
        if self.identity["dry_run"]:
            out.append("dry run with stub models")
        if self.identity["limit"]:
            out.append(f"smoke test on {self.identity['limit']} patients per set")
        if not self.identity["git_commit"]:
            out.append("not run from a git commit")
        if any(s.get("dirty_paths") for s in self.sessions):
            out.append("run from uncommitted code")
        return out


def by_strength(names: Sequence[str]) -> List[str]:
    return sorted(names, key=lambda r: (M.READERS[r]["family"], M.STRENGTH_RANK[r]))


# ---- analyze: Steps 1 and 2 ------------------------------------------------------------------------

def step1(run: Run, readers: Sequence[str]) -> Dict:
    out = {}
    for r in readers:
        rows = run.table(r, "calibration")
        out[r] = {}
        for q in M.QTYPE_ORDER:
            sub = [x for x in rows if x["qtype"] == q]
            if not sub:
                continue
            per = [{label: (c["drop"], c["share"]) for label, c in x["cuts"].items()} for x in sub]
            point = M.necessary_disclosure(per)
            low, high = M.bootstrap(lambda idx: M.necessary_disclosure([per[i] for i in idx]), len(per), 1000)
            out[r][q] = {"n": len(sub), "full_f1": M.mean([x["base"] for x in sub]), "necessary_disclosure": point,
                         "ci_low": low, "ci_high": high,
                         "frontier": {label: {"loss": M.mean([x["cuts"][label]["drop"] for x in sub]),
                                              "share": M.mean([x["cuts"][label]["share"] for x in sub])}
                                      for label in sub[0]["cuts"]}}
    return out


def crossover(run: Run, readers: Sequence[str], family: str) -> Optional[Dict]:
    members = [r for r in readers if M.READERS[r]["family"] == family]
    if len(members) < 2:
        return None
    sizes = [math.log2(M.READERS[r]["params_b"]) for r in members]
    c_mean = sum(sizes) / len(sizes)
    rows = []
    for r, size in zip(members, sizes):
        for x in run.table(r, "calibration"):
            if x["grounding"] is None:
                continue
            for cut in M.FIXED_CUTS:
                rows.append({"patient_id": x["patient_id"], "qtype": x["qtype"], "g": x["grounding"], "c": size - c_mean,
                             "cut": cut, "loss": x["cuts"][f"{cut:.1f}"]["drop"]})
    if not rows:
        return None
    g_mean = sum(r["g"] for r in rows) / len(rows)
    qtypes = sorted({r["qtype"] for r in rows})

    def design(r):
        g = r["g"] - g_mean
        return ([1.0, r["c"], g, r["c"] * g] + [1.0 if r["cut"] == c else 0.0 for c in M.FIXED_CUTS[1:]]
                + [1.0 if r["qtype"] == q else 0.0 for q in qtypes[1:]])

    fit = M.cluster_bootstrap_ols(rows, design, target_index=3, resamples=1000)
    verdict = "POSITIVE" if fit["ci_low"] > 0 else "NEGATIVE" if fit["ci_high"] < 0 else "NOT SHOWN"

    def slope(sub):
        if len({r["c"] for r in sub}) < 2:
            return None
        f = M.cluster_bootstrap_ols(sub, lambda r: [1.0, r["c"]], target_index=1, resamples=500)
        return {"slope": f["estimate"], "ci_low": f["ci_low"], "ci_high": f["ci_high"], "n_rows": f["n_rows"]}

    return {"family": family, "readers": members, "n_rows": fit["n_rows"], "n_patients": fit["n_clusters"],
            "interaction": fit["estimate"], "ci_low": fit["ci_low"], "ci_high": fit["ci_high"], "verdict": verdict,
            "capability_slope": {"low grounding (< 0.5)": slope([r for r in rows if r["g"] < 0.5]),
                                 "high grounding (>= 0.8)": slope([r for r in rows if r["g"] >= 0.8])},
            "capability_slope_by_qtype": {q: slope([r for r in rows if r["qtype"] == q]) for q in qtypes}}


def mechanism(run: Run, readers: Sequence[str]) -> Dict:
    out = {}
    loo_by_patient = collections.defaultdict(list)
    for r in run.loo:
        loo_by_patient[r["patient_id"]].append(r)
    for reader in readers:
        ans = run.answers(reader)
        if not run.loo_needed <= set(ans):
            continue
        per_q = collections.defaultdict(lambda: {"needed": [], "needed_scored_high": []})
        for pid, rows in loo_by_patient.items():
            p = run.by_patient[("calibration", pid)]
            base = C.squad_f1(ans[run.plan[("calibration", pid, "full")]["key"]], p["gold"])
            needed = [r for r in rows if base - C.squad_f1(ans[r["key"]], p["gold"]) >= M.NECESSITY_DROP]
            per_q[p["qtype"]]["needed"].append(len(needed))
            per_q[p["qtype"]]["needed_scored_high"] += [1.0 if r["score"] >= 0.5 else 0.0 for r in needed]
        out[reader] = {q: {"patients": len(v["needed"]), "mean_needed_sentences": M.mean(v["needed"]),
                           "share_of_needed_scored_at_least_0.5": M.mean(v["needed_scored_high"])}
                       for q, v in per_q.items()}
    return out


def cmd_analyze(args) -> Path:
    run = Run(args.run_dir)
    readers = by_strength([r for r in run.readers() if run.complete(r)])
    missing = sorted(set(run.readers()) - set(readers))
    s1 = step1(run, readers)
    result = {"run": run.dir.name, "generated_utc": now(), "blockers": run.blockers(), "readers": readers,
              "incomplete_readers": missing, "step1": s1,
              "step2": {"primary": crossover(run, readers, M.PRIMARY_FAMILY),
                        "replication": crossover(run, readers, M.REPLICATION_FAMILY)},
              "mechanism": mechanism(run, [r for r in readers if r in M.MECHANISM_READERS])}
    status = "NOT VALID: " + "; ".join(result["blockers"]) if result["blockers"] else "VALID"
    lines = [f"# Steps 1 and 2: {run.dir.name}", "", f"**{status}**", "",
             f"Readers with complete answers: {', '.join(readers) or 'none'}." +
             (f" Incomplete: {', '.join(missing)}." if missing else ""), "",
             "## Step 1: necessary disclosure (share of the note within 2 F1 points of the reader's own full-note score)", "",
             "| Reader | " + " | ".join(M.QTYPE_ORDER) + " |", "|---|" + "---|" * len(M.QTYPE_ORDER)]
    for r in readers:
        cells = []
        for q in M.QTYPE_ORDER:
            v = s1[r].get(q)
            cells.append("\u2013" if not v else f"{v['necessary_disclosure']:.2f} ({v['ci_low']:.2f}\u2013{v['ci_high']:.2f}); full F1 {v['full_f1']:.3f}")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    for name in ("primary", "replication"):
        x = result["step2"][name]
        lines += ["", f"## Step 2: crossover test, {name} family", ""]
        if not x:
            lines.append("Needs at least two complete readers of this family.")
            continue
        lines += [f"Readers {', '.join(x['readers'])}; {x['n_rows']} rows from {x['n_patients']} patients. "
                  f"Capability \u00d7 grounding coefficient {fmt(x['interaction'], 4, True)} "
                  f"(95% interval {fmt(x['ci_low'], 4, True)} to {fmt(x['ci_high'], 4, True)}): **{x['verdict']}**.", "",
                  "| Subset | Loss per doubling of model size | 95% interval |", "|---|---:|---|"]
        for label, v in list(x["capability_slope"].items()) + list(x["capability_slope_by_qtype"].items()):
            interval = "\u2013" if not v else fmt(v["ci_low"], 4, True) + " to " + fmt(v["ci_high"], 4, True)
            lines.append(f"| {label} | {fmt(v and v['slope'], 4, True)} | {interval} |")
    if result["mechanism"]:
        lines += ["", "## Step 2: mechanism (remove one sentence at a time)", "",
                  "| Reader | Question type | Patients | Sentences needed | Share of needed the selector scores \u2265 0.5 |",
                  "|---|---|---:|---:|---:|"]
        for r, per in result["mechanism"].items():
            for q, v in per.items():
                lines.append(f"| {r} | {q} | {v['patients']} | {fmt(v['mean_needed_sentences'], 2)} | "
                             f"{fmt(v['share_of_needed_scored_at_least_0.5'], 2)} |")
    md = write_report(run.dir, "analysis", result, "\n".join(lines) + "\n")
    print(f"ANALYSIS={md}", flush=True)
    return md


# ---- menu: Step 3 ----------------------------------------------------------------------------------

def choose_reference(run: "Run", complete: Sequence[str], requested: Optional[str]) -> str:
    """The pre-registered reference (gpt-oss-120b), or the one named with --reference. Never falls back on
    its own: switching to a fallback must be recorded under Deviations first, then named explicitly."""
    if requested:
        if requested not in run.readers() or not run.has(requested, M.REFERENCE_SCOPE):
            raise SystemExit(f"reference {requested} has not answered the whole note for every patient and cut 0.5 for the test set")
        return requested
    if M.DEFAULT_REFERENCE in run.readers() and run.has(M.DEFAULT_REFERENCE, M.REFERENCE_SCOPE):
        return M.DEFAULT_REFERENCE
    raise SystemExit(f"the pre-registered reference {M.DEFAULT_REFERENCE} has not answered everything it needs. Record "
                     f"the switch under Deviations in docs/prereg_menu.md, commit it, then name the reference with "
                     f"--reference (pre-registered fallbacks, in order: {', '.join(M.FALLBACK_REFERENCES)})")


def cmd_menu(args) -> Path:
    """Step 3. Per question type: order every (reader, cut) candidate on a selection third of the
    calibration patients, safest first; certify them in that order on the other two thirds, stopping at
    the first that fails (Learn-then-Test, fixed sequence); pick the certified candidate that sends least.
    Confidence is split across question types, so with probability 1 - delta every entry holds at once.
    The reference with the whole note is the yardstick (loss zero by definition) and the fallback."""
    run = Run(args.run_dir)
    readers = by_strength([r for r in run.readers() if run.complete(r)])
    if not readers:
        raise SystemExit("no reader has complete answers yet")
    reference = choose_reference(run, readers, args.reference)
    local = set(args.local.split(",")) if args.local else {r for r in readers if M.READERS[r]["params_b"] <= M.LOCAL_MAX_PARAMS_B
                                                            and not M.READERS[r].get("hosted")}
    qtypes = [q for q in M.QTYPE_ORDER if any(p["qtype"] == q for p in run.patients if p["role"] == "calibration")]
    level = M.DELTA / len(qtypes)
    labels = [M.tau_label(t) for t in M.GRID]
    cal = {r: run.table(r, "calibration", reference) for r in readers}
    menu, certificates = {}, {}
    for q in qtypes:
        ids = sorted(p["patient_id"] for p in run.patients if p["role"] == "calibration" and p["qtype"] == q)
        random.Random(f"{M.SEED}:{q}").shuffle(ids)
        cut_at = int(len(ids) * M.SELECTION_SHARE)
        select, certify_ids = set(ids[:cut_at]), ids[cut_at:]
        candidates = []
        for r in readers:
            rows = {x["patient_id"]: x for x in cal[r] if x["qtype"] == q}
            for lab in labels:
                if r == reference and lab == "full":
                    continue
                candidates.append({"reader": r, "cut": lab, "local": r in local, "strength": M.STRENGTH_RANK[r],
                                   "selection_drop": M.mean([rows[i]["cuts"][lab]["drop"] for i in select]),
                                   "share_sent": 0.0 if r in local else M.mean([rows[i]["cuts"][lab]["share"] for i in ids]),
                                   "tokens_sent": 0.0 if r in local else M.mean([rows[i]["cuts"][lab]["tokens"] for i in ids]),
                                   "drops": [rows[i]["cuts"][lab]["drop"] for i in certify_ids]})
        ordered = sorted((c for c in candidates if c["selection_drop"] is not None and c["selection_drop"] <= M.QUALITY_TARGET),
                         key=lambda c: (c["selection_drop"], -c["share_sent"], c["strength"], labels.index(c["cut"])))
        tested, certified = [], []
        for c in ordered:
            pv = M.pvalues(c["drops"], level)
            tested.append({k: c[k] for k in ("reader", "cut", "local", "share_sent", "selection_drop")} |
                          {"certification_drop": M.mean(c["drops"]), **pv})
            if pv["p"] > level:
                break
            certified.append(c)
        fallback = {"reader": reference, "cut": "full", "local": reference in local, "strength": M.STRENGTH_RANK[reference],
                    "share_sent": 0.0 if reference in local else 1.0, "selection_drop": 0.0, "drops": []}
        choice = min(certified + [fallback], key=lambda c: (c["share_sent"], c["strength"], labels.index(c["cut"])))
        menu[q] = {k: choice[k] for k in ("reader", "cut", "local", "share_sent", "selection_drop", "strength")}
        menu[q]["certification_drop"] = M.mean(choice["drops"]) if choice["drops"] else 0.0
        menu[q]["is_fallback"] = choice is fallback
        certificates[q] = {"selection_patients": len(select), "certification_patients": len(certify_ids),
                           "candidates": len(candidates), "ordered": len(ordered), "tested": tested,
                           "certified": len(certified)}
    best_local = max((r for r in readers if r in local),
                     key=lambda r: M.mean([x["cuts"]["full"]["f1"] for x in cal[r]]), default=None)
    policies = {"menu": {q: (e["reader"], e["cut"]) for q, e in menu.items()},
                "reference, whole note": {q: (reference, "full") for q in qtypes},
                "reference, fixed cut 0.5": {q: (reference, "0.5") for q in qtypes}}
    if best_local:
        policies[f"local only ({best_local}), whole note"] = {q: (best_local, "full") for q in qtypes}
    evaluation = evaluate(run, "test", policies, local, reference)
    ref_keys = [row["key"] for (role, pid, cut), row in run.plan.items() if (role, cut) in M.REFERENCE_SCOPE]
    ref_answers = run.answers(reference)
    empty = sum(1 for k in set(ref_keys) if not ref_answers.get(k, "").strip())
    result = {"run": run.dir.name, "generated_utc": now(), "blockers": run.blockers(), "reference": reference,
              "reference_hosted": bool(M.READERS[reference].get("hosted")), "reference_empty_answers": empty,
              "local_readers": sorted(local), "level_per_question_type": level, "menu": menu,
              "certificates": certificates, "test": evaluation, "price_per_million_tokens": args.price_per_mtok}
    smaller = [q for q in M.RECORD_QTYPES if q in menu and (menu[q]["local"] or menu[q]["strength"] < M.STRENGTH_RANK[reference])]
    v = evaluation["overall"]["menu"]
    result["verdicts"] = {
        "quality_non_inferior_to_reference": v["drop_ci_high"] is not None and v["drop_ci_high"] < M.QUALITY_TARGET,
        "sends_less_than_reference_whole_note": v["share_vs"].get("reference, whole note", {}).get("ci_high", 1) < 0,
        "sends_less_than_reference_fixed_cut": v["share_vs"].get("reference, fixed cut 0.5", {}).get("ci_high", 1) < 0,
        "record_types_with_a_smaller_or_local_model": smaller}
    frozen = {"run": run.dir.name, "generated_utc": result["generated_utc"], "reference": reference,
              "reference_named_explicitly": bool(args.reference), "local_readers": sorted(local), "entries": menu,
              "selector": run.identity["selector"], "code_commit": git_state()["commit"]}
    menu_path = run.dir / "menu.json"
    if menu_path.exists():
        menu_path = unique_path(run.dir / f"menu-{result['generated_utc']}.json")
    C.write_json_new(menu_path, frozen)
    result["frozen_menu"] = menu_path.name
    md = write_report(run.dir, "menu_report", result, render_menu(result))
    print(f"MENU={menu_path}\nREPORT={md}", flush=True)
    return md


def evaluate(run: Run, role: str, policies: Dict[str, Dict[str, Tuple[str, str]]], local: set, reference: str) -> Dict:
    needed: Dict[str, set] = collections.defaultdict(set)
    for pol in policies.values():
        for r, cut in pol.values():
            needed[r].add(cut)
    tables = {r: {x["patient_id"]: x for x in run.table(r, role, reference, sorted(cuts))} for r, cuts in needed.items()}
    patients = [p for p in sorted((p for p in run.patients if p["role"] == role), key=lambda p: p["index"])]
    per_policy = {}
    for name, pol in policies.items():
        rows = []
        for p in patients:
            if p["qtype"] not in pol:
                continue
            r, cut = pol[p["qtype"]]
            c = tables[r][p["patient_id"]]["cuts"][cut]
            rows.append({"patient_id": p["patient_id"], "qtype": p["qtype"], "f1": c["f1"], "drop": c["drop"],
                         "share": 0.0 if r in local else c["share"], "tokens": 0.0 if r in local else c["tokens"],
                         "safety_omitted": (c["safety_total"] - c["safety_kept"]) / c["safety_total"] if c["safety_total"] else 0.0})
        per_policy[name] = rows

    def summarize(rows, others):
        if not rows:
            return {}
        n = len(rows)
        low, high = M.bootstrap(lambda idx: M.mean([rows[i]["drop"] for i in idx]), n)
        out = {"n": n, "f1": M.mean([r["f1"] for r in rows]), "drop": M.mean([r["drop"] for r in rows]),
               "drop_ci_low": low, "drop_ci_high": high, "share": M.mean([r["share"] for r in rows]),
               "tokens": M.mean([r["tokens"] for r in rows]), "safety_omitted": M.mean([r["safety_omitted"] for r in rows]),
               "share_vs": {}}
        for oname, orows in others.items():
            paired = {r["patient_id"]: r for r in orows}
            diffs = [r["share"] - paired[r["patient_id"]]["share"] for r in rows if r["patient_id"] in paired]
            if diffs:
                lo, hi = M.bootstrap(lambda idx: M.mean([diffs[i] for i in idx]), len(diffs))
                out["share_vs"][oname] = {"mean_diff": M.mean(diffs), "ci_low": lo, "ci_high": hi}
        return out

    overall = {name: summarize(rows, {o: per_policy[o] for o in per_policy if o != name}) for name, rows in per_policy.items()}
    by_q = {q: {name: summarize([r for r in rows if r["qtype"] == q], {}) for name, rows in per_policy.items()}
            for q in M.QTYPE_ORDER}
    return {"overall": overall, "by_qtype": by_q}


def render_menu(res: Dict) -> str:
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    lines = [f"# Step 3: the certified menu, {res['run']}", "", f"**{status}**", "",
             f"Reference: {res['reference']} with the whole note. Readers treated as local (nothing leaves the hospital): "
             f"{', '.join(res['local_readers']) or 'none'}. Candidates are ordered on a third of the calibration patients "
             f"and certified in that order on the rest, at level {res['level_per_question_type']:.4f} per question type "
             f"(\u03b4 = {M.DELTA} split across types), quality target {M.QUALITY_TARGET} F1 against the reference. "
             f"{'The reference is hosted outside the hospital and reads synthetic notes only. ' if res['reference_hosted'] else ''}"
             f"Reference answers that came back empty: {res['reference_empty_answers']}. "
             f"Frozen menu written to `{res.get('frozen_menu', 'menu.json')}`.", "",
             "## The menu", "", "| Question type | Reader | Cut | Local | Share of note sent (calibration) | F1 lost (certification patients) | Candidates certified |",
             "|---|---|---|---|---:|---:|---:|"]
    for q in M.QTYPE_ORDER:
        e = res["menu"].get(q)
        if e:
            lines.append(f"| {q} | {e['reader']} | {e['cut']} | {'yes' if e['local'] else 'no'} | {e['share_sent']:.2f} | "
                         f"{fmt(e['certification_drop'], 3, True)} | {res['certificates'][q]['certified']}"
                         f"{' (fallback)' if e['is_fallback'] else ''} |")
    lines += ["", "## On the test patients", "", "| Policy | F1 | F1 lost vs reference (95% CI) | Share sent | Cloud tokens | Safety sentences left out |",
              "|---|---:|---|---:|---:|---:|"]
    for name, v in res["test"]["overall"].items():
        if v:
            lines.append(f"| {name} | {v['f1']:.3f} | {fmt(v['drop'], 3, True)} ({fmt(v['drop_ci_low'], 3, True)} to "
                         f"{fmt(v['drop_ci_high'], 3, True)}) | {v['share']:.2f} | {v['tokens']:.0f} | {v['safety_omitted']:.2f} |")
    menu_v = res["test"]["overall"].get("menu") or {}
    if menu_v.get("share_vs"):
        lines += ["", "| Menu minus | Share sent (95% CI) |", "|---|---|"]
        for oname, d in menu_v["share_vs"].items():
            lines.append(f"| {oname} | {fmt(d['mean_diff'], 3, True)} ({fmt(d['ci_low'], 3, True)} to {fmt(d['ci_high'], 3, True)}) |")
    lines += ["", "## Pre-registered verdicts", ""]
    for k, v in res["verdicts"].items():
        lines.append(f"- {k.replace('_', ' ')}: **{v}**")
    lines += ["", "## By question type (test)", "", "| Question type | Policy | F1 | F1 lost | Share sent |", "|---|---|---:|---:|---:|"]
    for q, per in res["test"]["by_qtype"].items():
        for name, v in per.items():
            if v:
                lines.append(f"| {q} | {name} | {v['f1']:.3f} | {fmt(v['drop'], 3, True)} | {v['share']:.2f} |")
    return "\n".join(lines) + "\n"


# ---- validate: Step 4 ------------------------------------------------------------------------------

def cmd_validate(args) -> Path:
    run = Run(args.run_dir)
    menus = sorted(run.dir.glob("menu*.json"))
    menus = [m for m in menus if not m.name.startswith("menu_report")]
    if args.menu is None and len(menus) != 1:
        raise SystemExit(f"{len(menus)} frozen menus in {run.dir}; name the one to validate with --menu")
    menu_file = args.menu or menus[0]
    frozen = json.loads(menu_file.read_text())
    reference, local = frozen["reference"], set(frozen["local_readers"])
    policies = {"menu": {q: (e["reader"], e["cut"]) for q, e in frozen["entries"].items()},
                "reference, whole note": {q: (reference, "full") for q in M.QTYPE_ORDER}}
    shift = evaluate(run, "shift", policies, local, reference)
    cal = [p for p in run.patients if p["role"] == "calibration"]
    sh = [p for p in run.patients if p["role"] == "shift"]
    warn = []
    ks = B.ks_two_sample([p["note_chars"] for p in cal], [p["note_chars"] for p in sh])
    if ks["approx_p"] is not None and ks["approx_p"] < 0.05:
        warn.append(f"note lengths differ (KS {ks['statistic']}, p about {ks['approx_p']})")
    gks = B.ks_two_sample([p["grounding"] for p in cal if p["grounding"] is not None],
                          [p["grounding"] for p in sh if p["grounding"] is not None])
    if gks["approx_p"] is not None and gks["approx_p"] < 0.05:
        warn.append(f"grounding differs (KS {gks['statistic']}, p about {gks['approx_p']})")
    cal_ids, sh_ids = sorted(int(p["patient_id"]) for p in cal), sorted(int(p["patient_id"]) for p in sh)
    if cal_ids and sh_ids and sum(cal_ids[0] <= x <= cal_ids[-1] for x in sh_ids) / len(sh_ids) < 0.5:
        warn.append(f"patients come from another part of the dataset (shift IDs from {sh_ids[0]:,})")
    within = {q: (per["menu"].get("drop") is not None and per["menu"]["drop"] <= M.QUALITY_TARGET)
              for q, per in shift["by_qtype"].items() if per.get("menu")}
    result = {"run": run.dir.name, "generated_utc": now(), "blockers": run.blockers(), "menu_file": menu_file.name,
              "reference": reference, "menu": frozen["entries"],
              "shift": shift, "shift_flags": warn, "within_target_by_qtype": within}
    status = "NOT VALID: " + "; ".join(result["blockers"]) if result["blockers"] else "VALID"
    lines = [f"# Step 4: the frozen menu on the shifted population, {run.dir.name}", "", f"**{status}**", "",
             f"Frozen menu: `{menu_file.name}`; reference {reference}.", "",
             "## Shift check (calibration against shift patients)", ""]
    lines += [f"- {w}" for w in warn] or ["- no difference flagged"]
    lines += ["", "## Quality and disclosure", "", "| Question type | Policy | F1 | F1 lost vs reference (95% CI) | Share sent | Within target |",
              "|---|---|---:|---|---:|---|"]
    for q, per in shift["by_qtype"].items():
        for name, v in per.items():
            if v:
                ok = "" if name != "menu" else ("yes" if within.get(q) else "no")
                lines.append(f"| {q} | {name} | {v['f1']:.3f} | {fmt(v['drop'], 3, True)} ({fmt(v['drop_ci_low'], 3, True)} to "
                             f"{fmt(v['drop_ci_high'], 3, True)}) | {v['share']:.2f} | {ok} |")
    md = write_report(run.dir, "validation", result, "\n".join(lines) + "\n")
    print(f"VALIDATION={md}", flush=True)
    return md


# ---- recheck: are stored answers reproducible? ------------------------------------------------------

def cmd_recheck(args) -> Path:
    """Answer the same random contexts again with the current code and compare with the stored answers.
    A verification, not a result: it never changes answers/. The sample is the same for every reader."""
    run = Run(args.run_dir)
    stored = run.answers(args.reader)
    keys = sorted(j["key"] for j in C.read_jsonl(run.dir / "jobs.jsonl"))
    sample = random.Random(M.SEED).sample(keys, min(args.n, len(keys)))
    missing = [k for k in sample if k not in stored]
    if missing:
        raise SystemExit(f"{args.reader} has no stored answer for {len(missing)} sampled contexts")
    jobs = {j["key"]: j for j in C.read_jsonl(run.dir / "jobs.jsonl") if j["key"] in set(sample)}
    engine = M.make_engine(args.reader, run.identity["engine"], run.identity["dry_run"], args.model_path,
                           args.batch_size, 1, None, 30, 8000, args.awq_loader)
    ordered = sorted(sample, key=lambda k: len(jobs[k]["context"]))
    fresh = engine.answer_batch([(jobs[k]["question"], jobs[k]["context"]) for k in ordered])
    rows = []
    for k, res in zip(ordered, fresh):
        sim = C.squad_f1(res["answer"], stored[k])
        rows.append({"key": k, "stored": stored[k], "new": res["answer"], "exact": res["answer"].strip() == stored[k].strip(),
                     "similarity": round(sim, 4)})
    git = git_state()
    summary = {"reader": args.reader, "awq_loader": args.awq_loader if M.READERS[args.reader].get("quant") else None,
               "n": len(rows), "exact": M.mean([1.0 if r["exact"] else 0.0 for r in rows]),
               "similarity": M.mean([r["similarity"] for r in rows]),
               "materially_different": M.mean([1.0 if r["similarity"] < 0.5 else 0.0 for r in rows]),
               "utc": now(), "code_commit": git["commit"], "run_commit": run.identity["git_commit"],
               "dirty_paths": git["dirty_paths"], "host": socket.gethostname(), "engine": engine.identity}
    out_dir = run.dir / "rechecks"
    out_dir.mkdir(exist_ok=True)
    tag = f"{args.reader}-{summary['awq_loader']}" if summary["awq_loader"] else args.reader
    path = unique_path(out_dir / f"{tag}-{summary['utc']}.json")
    C.write_json_new(path, {"summary": summary, "rows": rows})
    print(f"RECHECK={path}\n{args.reader}: exact {summary['exact']:.3f}, similarity {summary['similarity']:.3f}, "
          f"materially different {summary['materially_different']:.3f} (n = {summary['n']})", flush=True)
    return path


def cmd_recheck_summary(args) -> Path:
    """Apply the recheck rule recorded in docs/prereg_menu.md to every recheck in the run."""
    run = Run(args.run_dir)
    files = [p for p in (run.dir / "rechecks").glob("*.json") if not p.name.startswith("summary")]
    found = [json.loads(p.read_text())["summary"] for p in sorted(files, key=lambda p: p.stat().st_mtime_ns)]  # oldest first
    controls = [x for x in found if x["reader"] == M.CONTROL_READER and (args.control_host is None or x.get("host") == args.control_host)]
    if not controls:
        raise SystemExit(f"no recheck of the control reader {M.CONTROL_READER} yet"
                         + (f" on host {args.control_host}" if args.control_host else ""))
    control = controls[-1]
    lines = [f"# Recheck of stored answers: {run.dir.name}", "",
             f"Rule (docs/prereg_menu.md): accepted if the exact-match rate is at most {M.RECHECK_MAX_EXACT_GAP:.2f} "
             f"below the control's ({M.CONTROL_READER}: {control['exact']:.3f}) and the mean F1 between stored and new "
             f"answers is at least {M.RECHECK_MIN_SIMILARITY:.2f}.", "",
             "| Reader | AWQ loader | Host | Transformers | n | Exact match | Mean similarity | Materially different | Verdict |",
             "|---|---|---|---|---:|---:|---:|---:|---|"]
    verdicts = {}
    for x in found:
        ok = x["exact"] >= control["exact"] - M.RECHECK_MAX_EXACT_GAP and x["similarity"] >= M.RECHECK_MIN_SIMILARITY
        label = "control" if x is control else ("ACCEPTED" if ok else "NOT ACCEPTED")
        verdicts[f"{x['reader']}|{x['awq_loader']}|{x.get('host', '')}"] = label
        loader_text = x["awq_loader"] or "\u2013"
        stack = (x.get("engine") or {}).get("transformers") or "\u2013"
        lines.append(f"| {x['reader']} | {loader_text} | {x.get('host', '')} | {stack} | {x['n']} | {x['exact']:.3f} | {x['similarity']:.3f} | "
                     f"{x['materially_different']:.3f} | {label} |")
    obj = {"run": run.dir.name, "generated_utc": now(), "control": control, "rechecks": found, "verdicts": verdicts}
    path = unique_path(run.dir / "rechecks" / f"summary-{obj['generated_utc']}.md")
    C.write_json_new(path.with_suffix(".json"), obj)
    with open(path, "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"RECHECK_SUMMARY={path}", flush=True)
    return path


# ---- demo ------------------------------------------------------------------------------------------

def synthetic_records(n_per_type: int, start: int, seed: int = 1) -> List[dict]:
    rng = random.Random(seed + start)
    tasks = list(M.QTYPES)
    rows = []
    for t_i, task in enumerate(tasks):
        for i in range(n_per_type):
            pid = start + t_i * n_per_type + i
            sents = [f"On day {d} the patient number {pid} had finding {rng.randint(1, 99)} recorded by staff." for d in range(rng.randint(8, 16))]
            if task == "Abbreviation Expansion":
                sents.insert(3, "The patient had elevated HR on arrival.")
                q, a = "What does HR stand for in the note?", "HR stands for heart rate"
            else:
                k = rng.randrange(len(sents))
                q, a = f"What happened to patient {pid} on day {k}?", sents[k]
            note = " ".join(sents)
            rows.append({"patient_id": str(pid), "task": task, "qtype": M.QTYPES[task], "question": q, "answer": a,
                         "note": note, "grounding": M.grounding(a, note), "passes_original_filter": task != "Abbreviation Expansion"})
    return rows


def cmd_demo(args) -> Path:
    """Every stage on synthetic notes with stub models: a plumbing check, never a result."""
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for role, (n, start) in {"calibration": (30, 30000), "test": (15, 60000), "shift": (10, 120000)}.items():
        path = root / f"demo_{role}.jsonl"
        write_jsonl(path, synthetic_records(n, start))
        files[role] = {"path": str(path), "sha256": C.sha256_file(path), "patients": n * 4}
    lock = root / "demo_lock.json"
    lock.write_text(json.dumps({"sets": files}))
    ns = argparse.Namespace(lock=lock, dry_run=True, limit=None, selector="original", selector_checkpoint=None,
                            reader_path=None, engine="hf", loo_patients=8, out_root=root / "runs")
    run_dir = cmd_score(ns)
    for reader in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-7b", "qwen2.5-14b", "llama3.2-1b", "llama3.1-8b", "gpt-oss-120b"):
        cmd_answer(argparse.Namespace(run_dir=run_dir, reader=reader, shard="0/1", loo=None, model_path=None,
                                      batch_size=16, tensor_parallel=1, scope=None))
    cmd_analyze(argparse.Namespace(run_dir=run_dir))
    cmd_menu(argparse.Namespace(run_dir=run_dir, reference=None, local=None, price_per_mtok=None))
    return cmd_validate(argparse.Namespace(run_dir=run_dir, menu=None))


# ---- CLI -------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Disclosure-menu study (docs/prereg_menu.md).")
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("score")
    s.add_argument("--lock", type=Path, default=M.MENU_LOCK)
    s.add_argument("--selector", choices=C.SELECTORS, default="original")
    s.add_argument("--selector-checkpoint", type=Path)
    s.add_argument("--reader-path", type=Path, help="local Qwen2.5-3B snapshot, for counting tokens")
    s.add_argument("--engine", choices=["hf", "vllm"], default="hf", help="engine for every open reader in this run")
    s.add_argument("--loo-patients", type=int, default=150)
    s.add_argument("--limit", type=int, help="first N patients of each set: a smoke test")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = sub.add_parser("answer")
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--reader", required=True, choices=sorted(M.READERS))
    a.add_argument("--shard", default="0/1")
    a.add_argument("--loo", action=argparse.BooleanOptionalAction, default=None,
                   help="also answer the remove-one-sentence contexts (default: only the three mechanism readers)")
    a.add_argument("--model-path", help="local snapshot of the reader")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--tensor-parallel", type=int, default=1)
    a.add_argument("--scope", choices=["all", "reference"],
                   help="all contexts, or only what the Step 3 reference needs (default: reference for hosted readers)")
    a.add_argument("--tokenizer-path", help="hosted readers: local Qwen2.5-3B snapshot used to cap answers at 100 tokens")
    a.add_argument("--requests-per-minute", type=int, default=30, help="hosted readers: your plan's limit")
    a.add_argument("--tokens-per-minute", type=int, default=8000, help="hosted readers: your plan's limit")
    a.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="transformers", help="AWQ readers: which loader (recorded)")
    for name in ("analyze", "validate"):
        x = sub.add_parser(name)
        x.add_argument("--run-dir", type=Path, required=True)
        if name == "validate":
            x.add_argument("--menu", type=Path)
    m = sub.add_parser("menu")
    m.add_argument("--run-dir", type=Path, required=True)
    m.add_argument("--reference", choices=sorted(M.READERS))
    m.add_argument("--local", help="comma-separated readers run inside the hospital (default: open models up to 8B)")
    m.add_argument("--price-per-mtok", type=float, help="cloud input price per million tokens, for the cost column")
    rc = sub.add_parser("recheck")
    rc.add_argument("--run-dir", type=Path, required=True)
    rc.add_argument("--reader", required=True, choices=sorted(M.READERS))
    rc.add_argument("--n", type=int, default=M.RECHECK_SAMPLE)
    rc.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="transformers")
    rc.add_argument("--model-path")
    rc.add_argument("--batch-size", type=int, default=16)
    rs = sub.add_parser("recheck-summary")
    rs.add_argument("--run-dir", type=Path, required=True)
    rs.add_argument("--control-host", help="use the control recheck made on this host (the machine its answers came from)")
    d = sub.add_parser("demo")
    d.add_argument("--out-root", default="/tmp/menu_demo")
    args = p.parse_args(argv)
    {"score": cmd_score, "answer": cmd_answer, "analyze": cmd_analyze, "menu": cmd_menu, "validate": cmd_validate,
     "recheck": cmd_recheck, "recheck-summary": cmd_recheck_summary, "demo": cmd_demo}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Run the selector downstream-QA experiment on all 300 test patients (docs/prereg_selector_qa_300.md).

For each patient this builds seven contexts (full note, section rule, PubMedBERT selector, random
and lead sentences matched to the selector's length, tuned and base Laya), has Qwen2.5-3B answer
the question from each with the original run's prompt, and appends one scored row per
(patient, condition) to predictions.jsonl. At the end it re-answers 30 random pairs to measure
repeatability, then writes the report.

  python scripts/selqa_run.py --selector-checkpoint DIR [--reader-path SNAPSHOT]   # real run, GPU
  python scripts/selqa_run.py --resume reports/selqa300/RUN_ID --selector-checkpoint DIR ...
  python scripts/selqa_run.py --dry-run --limit 5                                  # no models
"""
from __future__ import annotations

import argparse
import datetime as dt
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
import selqa_common as C  # noqa: E402
import selqa_report  # noqa: E402

IGNORED_DIRTY_PREFIXES = ("reports/selqa300/", "reports/selqa_fresh/", "reports/calib/", "logs/")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Selector downstream-QA experiment (selqa300).")
    p.add_argument("--test-set", choices=C.TEST_SETS, default="original",
                   help="original: the 300 pinned patients; fresh: the set pinned by data/fresh_sets.lock.json")
    p.add_argument("--data", type=Path, help="defaults to the chosen test set's file")
    p.add_argument("--selector", choices=C.SELECTORS, default="original",
                   help="which selector checkpoint this is: original (ishaan@fb933ed) or a retrained one")
    p.add_argument("--selector-checkpoint", type=Path,
                   help="trained PubMedBERT selector directory (checkpoints/task_selector in the cluster clone)")
    p.add_argument("--reader-path", type=Path,
                   help="local Qwen2.5-3B-Instruct snapshot; its folder name must be the pinned revision")
    p.add_argument("--laya-tuned", type=Path, default=C.PORTED_ANIVARTH / "laya_tuned_test_full.json")
    p.add_argument("--laya-base", type=Path, default=C.PORTED_ANIVARTH / "laya_base_test_full.json")
    p.add_argument("--skip-laya", action="store_true",
                   help="drop both Laya conditions (a deviation: record it in the pre-registration)")
    p.add_argument("--out-root", type=Path, help="defaults to reports/selqa300 (original) or reports/selqa_fresh (fresh)")
    p.add_argument("--resume", type=Path, help="existing run directory to continue")
    p.add_argument("--limit", type=int, help="first N patients only: a smoke test, never a result")
    p.add_argument("--dry-run", action="store_true", help="stub selector and reader, no models or GPU")
    p.add_argument("--allow-dirty", action="store_true",
                   help="run from uncommitted code; the report then withholds verdicts")
    p.add_argument("--allow-checkpoint-mismatch", action="store_true",
                   help="accept a selector checkpoint whose eval_metrics.json differs from ishaan@fb933ed")
    return p.parse_args(argv)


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
        path = line[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path.startswith(IGNORED_DIRTY_PREFIXES) or "__pycache__/" in path or path.endswith(".pyc"):
            continue
        dirty.append(path)
    return {"commit": commit, "dirty_paths": dirty}


# ---------------------------------------------------------------- selector

def check_selector_checkpoint(ckpt: Optional[Path], allow_mismatch: bool, variant: str = "original") -> Dict:
    if ckpt is None:
        raise SystemExit("--selector-checkpoint is required for a real run")
    if not ckpt.is_dir():
        raise SystemExit(f"selector checkpoint not found: {ckpt}")
    weights = sorted(list(ckpt.glob("*.safetensors")) + list(ckpt.glob("pytorch_model*.bin")))
    if not weights:
        raise SystemExit(f"no weights (*.safetensors or pytorch_model*.bin) in {ckpt}. The original script "
                         "silently fell back to an untrained encoder in this case; this one stops.")
    if variant != "original":
        lock_path = C.selector_lock_path(variant)
        if not lock_path.exists():
            raise SystemExit(f"missing {lock_path}: train the {variant} selector with scripts/retrain_selector.py "
                             "and commit its lock file first")
        lock = json.loads(lock_path.read_text())
        print(f"selector checkpoint {ckpt}: hashing {len(weights)} weight file(s)", flush=True)
        hashes = {w.name: C.sha256_file(w) for w in weights}
        matches = hashes == lock["weights_sha256"]
        if not matches and not allow_mismatch:
            raise SystemExit(f"the weights in {ckpt} are not the {variant} selector recorded in {lock_path.name}")
        return {"variant": variant, "weights_sha256": hashes, "matches_lock": matches,
                "lock_sha256": C.sha256_file(lock_path)}
    tracked = C.PORTED_ISHAAN / "task_selector_eval_metrics.json"
    local = ckpt / "eval_metrics.json"
    matches = None
    if tracked.exists() and local.exists():
        matches = json.loads(tracked.read_text()) == json.loads(local.read_text())
    if matches is not True and not allow_mismatch:
        raise SystemExit(f"{local} is missing or differs from the copy committed at ishaan@fb933ed, so this may "
                         "be a different checkpoint (the hybrid retrain, say). Point --selector-checkpoint at the "
                         "original one, or pass --allow-checkpoint-mismatch and record why.")
    print(f"selector checkpoint {ckpt}: hashing {len(weights)} weight file(s)", flush=True)
    return {"variant": "original", "weights_sha256": {w.name: C.sha256_file(w) for w in weights},
            "eval_metrics_matches_fb933ed": matches}


def load_selector(ckpt: Path):
    import torch
    module = C.load_module("selqa_ported_selector_model", C.PORTED_ISHAAN / "selector_model.py")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return module.TaskConditionedTextSelector(model_name=str(ckpt), device=device)


class StubSelector:
    """Dry runs only: keeps the three sentences sharing the most words with the question."""

    def select_evidence(self, note: str, question: str, task: str, threshold: float,
                        fallback_to_full_note: bool) -> Dict:
        q_words = set(re.findall(r"\w+", question.lower()))
        sentences = C.split_sentences(note)
        ranked = sorted(range(len(sentences)),
                        key=lambda i: (-len(q_words & set(re.findall(r"\w+", sentences[i][2].lower()))), i))
        chosen = sorted(ranked[:3])
        context = "\n".join(note[sentences[i][0]:sentences[i][1]].strip() for i in chosen)
        return {"selected_context": context, "is_empty": not context, "used_fallback_sentence": False,
                "selected_sentence_scores": [], "spans_count": len(chosen)}


# ---------------------------------------------------------------- reader

class QwenReader:
    def __init__(self, reader_path: Optional[Path]):
        if reader_path is not None:
            if reader_path.name != C.READER_REVISION:
                raise SystemExit(f"--reader-path must be the snapshot folder named {C.READER_REVISION}, got {reader_path}")
            source, kwargs = str(reader_path), {"local_files_only": True}
        else:
            source, kwargs = C.READER_ID, {"revision": C.READER_REVISION}

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print("WARNING: no GPU visible; generation on CPU will take many hours", flush=True)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(source, **kwargs)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=dtype,
            device_map={"": self.device} if self.device.startswith("cuda") else "cpu", **kwargs)
        self.model.eval()
        self.identity = {"id": C.READER_ID, "revision": C.READER_REVISION, "dtype": str(dtype).replace("torch.", "")}
        self.environment = {"reader_path": str(reader_path) if reader_path else None,
                            "torch": torch.__version__, "transformers": transformers.__version__,
                            "gpu": torch.cuda.get_device_name(0) if self.device.startswith("cuda") else None}

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def answer(self, context: str, question: str) -> Dict:
        messages = [{"role": "system", "content": C.SYSTEM_PROMPT},
                    {"role": "user", "content": C.build_prompt(context, question)}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        start = time.time()
        with self.torch.no_grad():
            # Same call as the original run. temperature has no effect when do_sample=False; it is
            # kept so the generation config is identical.
            out = self.model.generate(**inputs, max_new_tokens=C.MAX_NEW_TOKENS, temperature=0.1, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        generated = out[0][inputs["input_ids"].shape[1]:]
        return {"answer": self.tok.decode(generated, skip_special_tokens=True).strip(),
                "output_tokens": int(generated.shape[0]), "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "generation_ms": round((time.time() - start) * 1000, 1)}


class StubReader:
    """Dry runs only: 'answers' with the first 15 words of the context."""
    identity = {"id": "stub", "revision": None, "dtype": None}
    environment = {"reader_path": None, "torch": None, "transformers": None, "gpu": None}

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def answer(self, context: str, question: str) -> Dict:
        words = context.split()[:15]
        return {"answer": " ".join(words), "output_tokens": len(words),
                "prompt_tokens": len(context.split()), "generation_ms": 0.0}


# ---------------------------------------------------------------- contexts

def build_contexts(records: Sequence[dict], selector, section_fn, count_tokens,
                   laya: Dict[str, Dict[str, str]], conditions: Sequence[str]) -> List[dict]:
    rows: List[dict] = []
    for n, rec in enumerate(records, 1):
        pid, note, question, task = rec["patient_id"], rec["note"], rec["question"], rec.get("task", "QA")
        made: Dict[str, tuple] = {"full_note": (note, {})}

        section_text, section_meta = section_fn(note)
        made["section_minimizer"] = (section_text, {"fallback_triggered": section_meta.get("fallback_triggered")})

        sel = selector.select_evidence(note, question, task=task, threshold=C.SELECTOR_THRESHOLD,
                                       fallback_to_full_note=False)
        selector_empty = bool(sel["is_empty"])
        selector_text = C.EMPTY_PLACEHOLDER if selector_empty else sel["selected_context"]
        made["pubmedbert_selector"] = (selector_text, {
            "is_empty": selector_empty, "used_fallback_sentence": bool(sel.get("used_fallback_sentence")),
            "n_sentences": sel.get("spans_count"), "scores": sel.get("selected_sentence_scores")})

        target = 0 if selector_empty else count_tokens(selector_text)
        for cond, built in (("random_matched", C.random_matched(note, pid, target, count_tokens)),
                            ("lead_matched", C.lead_matched(note, target, count_tokens))):
            made[cond] = (built["context"], {"is_empty": built["is_empty"], "over_target": built["over_target"],
                                             "n_sentences": built["n_sentences"], "target_tokens": target})

        for cond in C.LAYA_CONDITIONS:
            if cond in conditions:
                text = laya[cond][pid]
                empty = not text.strip()
                made[cond] = (C.EMPTY_PLACEHOLDER if empty else text, {"is_empty": empty})

        note_tokens = count_tokens(note)
        for cond in conditions:
            text, meta = made[cond]
            placeholder = bool(meta.get("is_empty"))
            context_tokens = 0 if placeholder else count_tokens(text)
            rows.append({"index": rec["index"], "patient_id": pid, "task": task, "condition": cond,
                         "context": text, "context_sha256": C.sha256_text(text),
                         "context_is_placeholder": placeholder, "context_tokens": context_tokens,
                         "note_tokens": note_tokens, "disclosure": round(context_tokens / max(1, note_tokens), 4),
                         "legacy_reduction_pct": C.legacy_reduction_pct(note, text), "meta": meta})
        if n % 50 == 0 or n == len(records):
            print(f"contexts: {n}/{len(records)} patients", flush=True)
    return rows


# ---------------------------------------------------------------- main

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    real = not args.dry_run
    git = git_state()
    if real and git["dirty_paths"] and not args.allow_dirty:
        raise SystemExit("uncommitted changes:\n  " + "\n  ".join(git["dirty_paths"][:20]) +
                         "\nCommit the code and pre-registration first so the run is tied to a commit, "
                         "or pass --allow-dirty (the report will then withhold verdicts).")
    pinned = C.pinned_test_set(args.test_set) if (real or args.test_set == "fresh") else C.pinned_test_set("original")
    if args.data is None:
        args.data = Path(pinned["path"])
    if args.out_root is None:
        args.out_root = C.REPO_ROOT / "reports" / ("selqa300" if args.test_set == "original" else "selqa_fresh")
    if args.test_set == "fresh" and not args.skip_laya:
        print("fresh test set: Laya selections exist only for the original patients, so both Laya conditions are "
              "left out (docs/prereg_fresh_sets.md)", flush=True)
        args.skip_laya = True
    conditions = [c for c in C.CONDITIONS if not (args.skip_laya and c in C.LAYA_CONDITIONS)]

    records = C.load_records(args.data)
    data_sha = C.sha256_file(args.data)
    if real and data_sha != pinned["sha256"]:
        raise SystemExit(f"{args.data} has SHA-256 {data_sha}, expected {pinned['sha256']} for the {args.test_set} "
                         "test set. Run scripts/selqa_import.sh (original) or check data/fresh_sets.lock.json (fresh).")
    if real and args.test_set == "fresh":
        if not C.USED_IDS.exists():
            raise SystemExit(f"missing {C.USED_IDS}: run scripts/calib_import.sh first")
        seen = {r["patient_id"] for r in records} & set(C.USED_IDS.read_text().split())
        if seen:
            raise SystemExit(f"{len(seen)} fresh test patients were used to train or select the selector")
    if args.limit:
        records = records[:args.limit]

    laya: Dict[str, Dict[str, str]] = {}
    laya_identity: Dict[str, Dict] = {}
    for cond, path in (("laya_tuned", args.laya_tuned), ("laya_base", args.laya_base)):
        if cond in conditions:
            laya[cond], check = C.load_laya_selections(path, records, data_sha if real else None)
            laya_identity[cond] = {"sha256": C.sha256_file(path), **check}

    if real:
        selector_identity = check_selector_checkpoint(args.selector_checkpoint, args.allow_checkpoint_mismatch,
                                                      args.selector)
    else:
        selector_identity = {"stub": True, "variant": args.selector}
    section_fn = C.load_module("selqa_ported_section_extractor",
                               C.PORTED_ISHAAN / "section_extractor.py").extract_clinical_sections

    identity = json.loads(json.dumps({
        "experiment": "selqa300", "prereg": "docs/prereg_selector_qa_300.md",
        "git_commit": git["commit"], "dry_run": args.dry_run, "limit": args.limit, "conditions": conditions,
        "data": {"test_set": args.test_set, "path": str(args.data), "sha256": data_sha, "patients": len(records)},
        "selector": selector_identity, "laya": laya_identity,
        "settings": {"max_new_tokens": C.MAX_NEW_TOKENS, "selector_threshold": C.SELECTOR_THRESHOLD,
                     "empty_placeholder": C.EMPTY_PLACEHOLDER, "baseline_seed": C.BASELINE_SEED,
                     "repeat_check_pairs": C.REPEAT_CHECK_PAIRS},
    }))

    def identity_diff(stored: Dict, current: Dict) -> List[str]:
        return sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))

    if args.resume:
        run_dir = args.resume
        stored = json.loads((run_dir / "manifest.json").read_text())["identity"]
        # The reader's identity is known only after loading it; check everything else first.
        diff = identity_diff({k: v for k, v in stored.items() if k != "reader"}, identity)
        if diff:
            raise SystemExit(f"--resume: this invocation differs from the run in {run_dir} on {diff}; "
                             "start a new run instead")

    if real:
        selector = load_selector(args.selector_checkpoint)
        reader = QwenReader(args.reader_path)
    else:
        selector, reader = StubSelector(), StubReader()
    identity["reader"] = reader.identity

    if args.resume:
        if identity_diff(stored, identity):
            raise SystemExit(f"--resume: the reader differs from the run in {run_dir}")
    else:
        tag = "dryrun" if args.dry_run else ("smoke" if args.limit else "full")
        suffix = "" if args.selector == "original" else f"-{args.selector}"
        run_dir = args.out_root / f"{now_utc()}-{(git['commit'] or 'nogit')[:7]}-{tag}{suffix}"
        run_dir.mkdir(parents=True, exist_ok=False)
        C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": now_utc()})
    C.append_jsonl(run_dir / "sessions.jsonl", {
        "started_utc": now_utc(), "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(), "dirty_paths": git["dirty_paths"],
        "selector_checkpoint": str(args.selector_checkpoint) if args.selector_checkpoint else None,
        **reader.environment})
    print(f"RUN_DIR={run_dir}", flush=True)

    contexts_path = run_dir / "contexts.jsonl"
    expected = len(records) * len(conditions)
    if contexts_path.exists():
        contexts = C.read_jsonl(contexts_path)
        if len(contexts) != expected:
            raise SystemExit(f"{contexts_path} has {len(contexts)} rows, expected {expected}; start a new run")
    else:
        contexts = build_contexts(records, selector, section_fn, reader.count_tokens, laya, conditions)
        partial = contexts_path.with_name("contexts.jsonl.partial")
        with open(partial, "w", encoding="utf-8") as f:
            for row in contexts:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        partial.replace(contexts_path)

    gold = {r["patient_id"]: r for r in records}
    predictions_path = run_dir / "predictions.jsonl"
    done = {(r["patient_id"], r["condition"]) for r in C.read_jsonl(predictions_path)}
    todo = [c for c in contexts if (c["patient_id"], c["condition"]) not in done]
    print(f"answers: {len(done)} done, {len(todo)} to go", flush=True)
    start = time.time()
    for i, ctx in enumerate(todo, 1):
        rec = gold[ctx["patient_id"]]
        out = reader.answer(ctx["context"], rec["question"])
        row = {k: ctx[k] for k in ("index", "patient_id", "task", "condition", "context_sha256",
                                   "context_is_placeholder", "context_tokens", "note_tokens", "disclosure",
                                   "legacy_reduction_pct")}
        row["over_target"] = ctx["meta"].get("over_target")
        row.update(out)
        row["hit_limit"] = out["output_tokens"] >= C.MAX_NEW_TOKENS
        row["gold_answer"] = rec["answer"]
        row.update(C.score_answer(out["answer"], rec["answer"]))
        C.append_jsonl(predictions_path, row)
        if i % 50 == 0 or i == len(todo):
            rate = (time.time() - start) / i
            print(f"answers: {len(done) + i}/{expected}, about {rate * (len(todo) - i) / 60:.0f} min left", flush=True)

    predictions = {(r["patient_id"], r["condition"]): r for r in C.read_jsonl(predictions_path)}
    repeat_path = run_dir / "repeat.jsonl"
    repeated = {(r["patient_id"], r["condition"]) for r in C.read_jsonl(repeat_path)}
    sample = random.Random(C.BASELINE_SEED + 1).sample(sorted(predictions), min(C.REPEAT_CHECK_PAIRS, len(predictions)))
    by_key = {(c["patient_id"], c["condition"]): c for c in contexts}
    for key in sample:
        if key in repeated:
            continue
        out = reader.answer(by_key[key]["context"], gold[key[0]]["question"])
        C.append_jsonl(repeat_path, {"patient_id": key[0], "condition": key[1], "answer": out["answer"],
                                     "same_as_first": out["answer"] == predictions[key]["answer"]})

    status = {"updated_utc": now_utc(), "rows": len(predictions), "expected_rows": expected,
              "complete": len(predictions) == expected}
    (run_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    report = selqa_report.write_report(run_dir)
    print(f"REPORT={report}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

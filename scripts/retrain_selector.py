#!/usr/bin/env python3
"""Retrain the PubMedBERT selector with the original training code (docs/prereg_retrain_wide.md).

  python scripts/retrain_selector.py --variant narrow --output-dir CKPT_ROOT/task_selector_narrow
  python scripts/retrain_selector.py --variant wide   --output-dir CKPT_ROOT/task_selector_wide

Both variants run ishaan@fb933ed experiments/train_selector.py, copied byte for byte to
ported/ishaan_fb933ed/train/ by scripts/retrain_import.sh, with the hyperparameters of the original
job (scripts/submit_train_selector_4gpu.sh) and one fixed seed. Only the training data differ:

  narrow  the original 3,000 training and 300 validation patients (IDs up to 21,096): a control
          that separates the effect of retraining from the effect of the data
  wide    3,000 and 300 patients drawn across the dataset (data/wide_sets.lock.json)

At the end it writes data/selector_checkpoint_<variant>.lock.json with the weight hashes; commit
that file before any evaluation, which then accepts only weights matching it. Nothing is
overwritten: an existing output directory or lock file stops the run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import random
import socket
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_run  # noqa: E402  (git_state, require_clean)
import selqa_common as C  # noqa: E402

TRAIN_SCRIPT = C.PORTED_ISHAAN / "train" / "experiments" / "train_selector.py"
HYPERPARAMETERS = {"epochs": 5, "batch_size": 16, "lr": 3e-5, "pos_weight": 2.5}  # as in submit_train_selector_4gpu.sh
BASE_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
SEED = 20261105


def training_data(variant: str, dry_run: bool) -> Dict:
    if variant == "narrow":
        sets = {"train": {"path": "data/selector_train.jsonl", "sha256": C.NARROW_TRAIN_SHA256},
                "val": {"path": "data/selector_val.jsonl", "sha256": C.NARROW_VAL_SHA256}}
    elif variant == "wide":
        if not C.WIDE_LOCK.exists():
            raise SystemExit(f"missing {C.WIDE_LOCK}: build the wide sets first (scripts/retrain_build_sets.py)")
        sets = {k: v for k, v in json.loads(C.WIDE_LOCK.read_text())["sets"].items() if k in ("train", "val")}
    else:
        raise SystemExit(f"unknown variant {variant!r}")
    for name, info in sets.items():
        path = C.REPO_ROOT / info["path"]
        if not path.exists():
            raise SystemExit(f"missing {path}")
        actual = C.sha256_file(path)
        if actual != info["sha256"] and not dry_run:
            raise SystemExit(f"{path} has SHA-256 {actual}, expected {info['sha256']}")
        info["absolute"] = str(path)
    return sets


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def fake_train(train_file, val_file, output_dir, model_name, **_):
    """Dry runs only: writes a checkpoint-shaped directory without training anything."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"model": model_name}))
    (out / "model.safetensors").write_bytes(f"fake weights from {Path(train_file).name}".encode())
    (out / "eval_metrics.json").write_text(json.dumps({"best_epoch": 1, "val_f1": 0.5}))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Retrain the selector (docs/prereg_retrain_wide.md).")
    p.add_argument("--variant", choices=["narrow", "wide"], required=True)
    p.add_argument("--output-dir", type=Path, required=True, help="outside the repository, e.g. CKPT_ROOT/task_selector_wide")
    p.add_argument("--base-model", default=BASE_MODEL, help="hub id or a local snapshot of the same model")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="no training: checks the plumbing and writes a fake checkpoint")
    p.add_argument("--lock-path", type=Path, help="tests only")
    args = p.parse_args(argv)

    git = calib_run.git_state()
    if git["dirty_paths"]:  # another variant's freshly written lock file is not a code change
        git["dirty_paths"] = [p for p in git["dirty_paths"]
                              if not (p.startswith("data/selector_checkpoint_") and p.endswith(".lock.json"))]
    calib_run.require_clean(git, args.allow_dirty, args.dry_run)
    lock_path = args.lock_path or C.selector_lock_path(args.variant)
    if lock_path.exists():
        raise SystemExit(f"{lock_path} exists: the {args.variant} selector is already trained; locks are never overwritten")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"{args.output_dir} is not empty; checkpoints are never overwritten")
    try:
        args.output_dir.resolve().relative_to(C.REPO_ROOT.resolve())
        raise SystemExit("--output-dir must be outside the repository, so weights never enter git")
    except ValueError:
        pass
    data = training_data(args.variant, args.dry_run)

    seed_everything(SEED)
    started = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    environment = {"host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                   "python": platform.python_version()}
    if args.dry_run:
        train = fake_train
    else:
        import torch
        import transformers
        environment.update({"torch": torch.__version__, "transformers": transformers.__version__,
                            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]})
        train = C.load_module("ported_train_selector", TRAIN_SCRIPT).train
    print(f"training the {args.variant} selector on {data['train']['path']} with {HYPERPARAMETERS}, seed {SEED}", flush=True)
    train(train_file=data["train"]["absolute"], val_file=data["val"]["absolute"], output_dir=str(args.output_dir),
          model_name=args.base_model, **HYPERPARAMETERS)

    weights = sorted(list(args.output_dir.glob("*.safetensors")) + list(args.output_dir.glob("pytorch_model*.bin")))
    if not weights:
        raise SystemExit(f"training finished without writing weights to {args.output_dir}")
    record = {
        "variant": args.variant, "started_utc": started,
        "finished_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "git_commit": git["commit"], "dirty_paths": git["dirty_paths"], "dry_run": args.dry_run,
        "training_code": {"path": str(TRAIN_SCRIPT.relative_to(C.REPO_ROOT)) if TRAIN_SCRIPT.exists() else None,
                          "sha256": C.sha256_file(TRAIN_SCRIPT) if TRAIN_SCRIPT.exists() else None},
        "data": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in data.items()},
        "base_model": args.base_model, "hyperparameters": HYPERPARAMETERS, "seed": SEED,
        "checkpoint_dir": str(args.output_dir),
        "weights_sha256": {w.name: C.sha256_file(w) for w in weights},
        "eval_metrics": json.loads((args.output_dir / "eval_metrics.json").read_text()),
        "environment": environment,
    }
    C.write_json_new(args.output_dir / "training_record.json", record)
    C.write_json_new(lock_path, record)
    print(f"LOCK={lock_path}\nbest validation token F1 {record['eval_metrics'].get('val_f1')} "
          f"at epoch {record['eval_metrics'].get('best_epoch')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

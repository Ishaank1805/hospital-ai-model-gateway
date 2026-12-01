#!/usr/bin/env python3
"""Build the training and validation sets for the "wide" selector (docs/prereg_retrain_wide.md).

Same filters as the original preparation (the copied extract_gold_spans, three tasks, notes of
100-4,000 characters, 80% answer alignment), same sizes as the original (3,000 and 300), and the
original training set's task mix. The difference is where the patients come from: drawn at random
from every eligible patient in the dataset, instead of the first usable records in dataset order.
Excluded: the original training, validation and test patients, and both fresh sets, so every
evaluation set stays unseen.

  python scripts/retrain_build_sets.py asclepius --prefix data/wide_ --lock

Run it where the internet and the `datasets` library are available. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_build_set as B  # noqa: E402
import selqa_common as C  # noqa: E402

ORIGINAL_TRAIN = C.REPO_ROOT / "data" / "selector_train.jsonl"
ORIGINAL_VAL = C.REPO_ROOT / "data" / "selector_val.jsonl"


def pinned_records(path: Path, sha: str, label: str):
    if not path.exists():
        raise SystemExit(f"missing {path}: run scripts/retrain_import.sh first")
    if C.sha256_file(path) != sha:
        raise SystemExit(f"{path} is not the pinned {label}")
    return C.load_records(path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["asclepius", "file"])
    p.add_argument("--input", type=Path, help="file mode: a JSONL of records")
    p.add_argument("--hf-dataset", default=B.HF_DATASET)
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--seed", type=int, default=B.SEED)
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--lock", action="store_true")
    p.add_argument("--lock-path", type=Path, default=C.WIDE_LOCK)
    p.add_argument("--unpinned", action="store_true", help="tests only: skip the hash checks on the excluded sets")
    args = p.parse_args(argv)

    outputs = {"train": Path(f"{args.prefix}train.jsonl"), "val": Path(f"{args.prefix}val.jsonl")}
    for path in list(outputs.values()) + ([args.lock_path] if args.lock else []):
        if path.exists():
            raise SystemExit(f"{path} exists; sets and locks are never overwritten")

    if args.unpinned:
        train, val = C.load_records(ORIGINAL_TRAIN), C.load_records(ORIGINAL_VAL)
        test = C.load_records(C.DEFAULT_DATA)
    else:
        train = pinned_records(ORIGINAL_TRAIN, C.NARROW_TRAIN_SHA256, "original training set")
        val = pinned_records(ORIGINAL_VAL, C.NARROW_VAL_SHA256, "original validation set")
        test = pinned_records(C.DEFAULT_DATA, C.DATA_SHA256, "original test set")
    fresh_test = C.pinned_test_set("fresh")
    fresh_cal = C.fresh_calibration()
    fresh = (pinned_records(Path(fresh_test["path"]), fresh_test["sha256"], "fresh test set")
             + pinned_records(Path(fresh_cal["path"]), fresh_cal["sha256"], "fresh calibration set"))
    excluded = {r["patient_id"] for r in val + test + fresh}  # the training patients are excluded by build()

    if args.mode == "file":
        if args.input is None:
            raise SystemExit("file mode needs --input")
        rows: Iterable[dict] = C.read_jsonl(args.input)
        source = {"mode": "file", "input": str(args.input), "sha256": C.sha256_file(args.input)}
    else:
        from datasets import load_dataset

        ds = load_dataset(args.hf_dataset, split="train")
        rows = iter(ds)
        source = {"mode": "asclepius", "hf_dataset": args.hf_dataset,
                  "fingerprint": getattr(ds, "_fingerprint", None), "rows": len(ds)}

    # build() takes its task mix from, and excludes, the reference set: here the original training set.
    sets, report = B.build(rows, train, excluded, {"train": args.n_train, "val": args.n_val}, args.seed,
                           filters="original", min_patient_id=None)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    files = {}
    for name, path in outputs.items():
        B.write_new_jsonl(path, sets[name])
        files[name] = {"path": os.path.relpath(path.resolve(), C.REPO_ROOT), "sha256": C.sha256_file(path),
                       "patients": len(sets[name])}
    report["reference_for_task_mix"] = report.pop("original_test")
    manifest = {"created_utc": created, "source": source, "seed": args.seed, "sets": files,
                "excluded": {"original_train": len(train), "original_val": len(val), "original_test": len(test),
                             "fresh_sets": len(fresh)},
                "prepare_script_sha256": C.sha256_file(B.PREPARE_SCRIPT) if B.PREPARE_SCRIPT.exists() else None, **report}
    manifest_path = Path(f"{args.prefix}sets.manifest.json")
    C.write_json_new(manifest_path, manifest)
    if args.lock:
        C.write_json_new(args.lock_path, {"created_utc": created,
                                          "manifest": os.path.relpath(manifest_path.resolve(), C.REPO_ROOT), "sets": files})
    print(json.dumps({"sets": files, "eligible_patients": report["eligible_patients"], "dropped": report["dropped"],
                      "patient_ids": {k: v["patient_ids"] for k, v in report["splits"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

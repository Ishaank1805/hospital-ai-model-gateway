#!/usr/bin/env python3
"""Build calibration and test sets of patients the selector never saw.

Default filters are the original ones: the copied ishaan@fb933ed preparation script's tasks, its
100-4,000 character note limit, and its rule that at least 80% of the answer's words must be found
in note sentences (`extract_gold_spans`, imported from ported/, so the rule is the same code).

  # Fresh calibration and test sets, drawn together from one pool beyond the training ID range,
  # pinned by data/fresh_sets.lock.json (docs/prereg_fresh_sets.md):
  python scripts/calib_build_set.py asclepius --splits calibration=500,test=300 \\
      --outside-training-range --prefix data/fresh_ --lock

  # One set, as for the first Direction 3 run (that run used --filters test-shape):
  python scripts/calib_build_set.py asclepius --n 500 --out data/calibration_X.jsonl

Sets drawn together are split at random by patient after matching the original test set's task
mix, so calibration and test patients are exchangeable by construction. Nothing is overwritten.
`asclepius` downloads the source with the `datasets` library (run it where the internet is
reachable); `file` takes a JSONL with the same fields.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import random
import sys
import types
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selqa_common as C  # noqa: E402

USED_IDS = C.USED_IDS
HF_DATASET = "starmpcc/Asclepius-Synthetic-Clinical-Notes"
FIELDS = ("patient_id", "task", "question", "answer", "note")
ALIGNMENT_FIELDS = ("gold_spans", "evidence_recall", "coverage_ratio", "sentences_selected")
SEED = 20261105
ORIGINAL_NOTE_CHARS = (100, 4000)
ORIGINAL_MIN_RECALL = 0.80
PREPARE_SCRIPT = C.PORTED_ISHAAN / "prepare_selector_dataset.py"


def load_original_pipeline():
    """The copied original preparation script, refusing to run if its filters are not the ones assumed."""
    if not PREPARE_SCRIPT.exists():
        raise SystemExit(f"missing {PREPARE_SCRIPT}: run scripts/calib_import.sh first")
    source = PREPARE_SCRIPT.read_text()
    for needle in ("len(note) < 100 or len(note) > 4000", "min_recall=0.80", "ELIGIBLE_TASKS"):
        if needle not in source:
            raise SystemExit(f"{PREPARE_SCRIPT} no longer contains {needle!r}; the filters here would not match it")
    if "datasets" not in sys.modules:
        try:
            import datasets  # noqa: F401
        except ImportError:  # the script imports it at the top but only needs it to download
            stub = types.ModuleType("datasets")
            stub.load_dataset = None
            sys.modules["datasets"] = stub
    return C.load_module("selqa_ported_prepare", PREPARE_SCRIPT)


def quantiles(values: Sequence[float], qs=(0.1, 0.5, 0.9)) -> List[float]:
    s = sorted(values)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs] if s else []


def ks_two_sample(a: Sequence[float], b: Sequence[float]) -> Dict:
    a, b = sorted(a), sorted(b)
    if not a or not b:
        return {"statistic": None, "approx_p": None}
    i = j = 0
    d = 0.0
    for x in sorted(set(a) | set(b)):
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    ne = len(a) * len(b) / (len(a) + len(b))
    return {"statistic": round(d, 4), "approx_p": round(min(1.0, 2 * math.exp(-2 * ne * d * d)), 4)}


def quotas_for(n: int, task_counts: Dict[str, int]) -> Dict[str, int]:
    """Per-task counts proportional to task_counts, largest remainders first, summing to n."""
    total = sum(task_counts.values())
    exact = {t: n * c / total for t, c in task_counts.items()}
    quota = {t: int(v) for t, v in exact.items()}
    for t in sorted(exact, key=lambda t: (exact[t] - quota[t], t), reverse=True)[: n - sum(quota.values())]:
        quota[t] += 1
    return quota


def id_summary(records: Sequence[dict]) -> Dict:
    ids = sorted(int(r["patient_id"]) for r in records)
    if not ids:
        return {}
    return {"min": ids[0], "median": ids[len(ids) // 2], "max": ids[-1],
            "bands": dict(collections.Counter(C.id_band(r["patient_id"]) for r in records))}


def build(rows: Iterable[dict], test: Sequence[dict], used: set, splits: Dict[str, int], seed: int,
          filters: str = "original", min_patient_id: Optional[int] = None, pipeline=None) -> Tuple[Dict[str, List[dict]], Dict]:
    tasks = collections.Counter(r["task"] for r in test)
    test_lengths = [len(r["note"]) for r in test]
    if filters == "original":
        pipeline = pipeline or load_original_pipeline()
        allowed_tasks = set(pipeline.ELIGIBLE_TASKS)
        lo, hi = ORIGINAL_NOTE_CHARS
    elif filters == "test-shape":
        allowed_tasks = set(tasks)
        lo, hi = min(test_lengths), max(test_lengths)
    else:
        raise SystemExit(f"unknown filters {filters!r}")
    test_ids = {r["patient_id"] for r in test}
    dropped = collections.Counter()
    by_patient: Dict[str, List[dict]] = collections.defaultdict(list)
    seen = 0
    for raw in rows:
        seen += 1
        missing = [f for f in FIELDS if f not in raw]
        if missing:
            raise SystemExit(f"source records lack {missing}; found fields {sorted(raw)}")
        rec = {f: raw[f] for f in FIELDS}
        rec["patient_id"] = str(rec["patient_id"])
        if rec["patient_id"] in used or rec["patient_id"] in test_ids:
            dropped["used_or_test"] += 1
            continue
        if min_patient_id is not None and int(rec["patient_id"]) < min_patient_id:
            dropped["id_range"] += 1
            continue
        if rec["task"] not in allowed_tasks:
            dropped["task"] += 1
            continue
        if not lo <= len(rec["note"]) <= hi:
            dropped["length"] += 1
            continue
        if filters == "original":
            alignment = pipeline.extract_gold_spans(rec["note"], rec["question"], rec["answer"], min_recall=ORIGINAL_MIN_RECALL)
            if alignment is None:
                dropped["alignment"] += 1
                continue
            rec.update({k: alignment[k] for k in ALIGNMENT_FIELDS})
        by_patient[rec["patient_id"]].append(rec)

    rng = random.Random(seed)
    one_each = [rng.choice(sorted(recs, key=lambda r: (r["task"], r["question"]))) for _, recs in sorted(by_patient.items())]
    pools: Dict[str, List[dict]] = collections.defaultdict(list)
    for rec in one_each:
        pools[rec["task"]].append(rec)
    quotas = {name: quotas_for(n, tasks) for name, n in splits.items()}
    out: Dict[str, List[dict]] = {name: [] for name in splits}
    for task in sorted(tasks):
        need = sum(q[task] for q in quotas.values())
        if len(pools[task]) < need:
            raise SystemExit(f"only {len(pools[task])} eligible patients for {task!r}, need {need}")
        drawn = rng.sample(sorted(pools[task], key=lambda r: r["patient_id"]), need)
        start = 0
        for name in splits:
            out[name] += drawn[start:start + quotas[name][task]]
            start += quotas[name][task]
    for name in out:
        rng.shuffle(out[name])

    report = {
        "source_records": seen, "dropped": dict(dropped), "eligible_patients": len(one_each),
        "filters": {"kind": filters, "tasks": sorted(allowed_tasks), "note_chars": [lo, hi],
                    "min_answer_recall": ORIGINAL_MIN_RECALL if filters == "original" else None,
                    "min_patient_id": min_patient_id, "one_question_per_patient": True},
        "splits": {name: {"patients": len(recs), "tasks": dict(collections.Counter(r["task"] for r in recs)),
                          "note_chars_q10_q50_q90": quantiles([len(r["note"]) for r in recs]),
                          "patient_ids": id_summary(recs),
                          "note_chars_ks_vs_original_test": ks_two_sample([len(r["note"]) for r in recs], test_lengths)}
                   for name, recs in out.items()},
        "original_test": {"tasks": dict(tasks), "note_chars_q10_q50_q90": quantiles(test_lengths),
                          "patient_ids": id_summary(test)},
    }
    names = list(out)
    if len(names) == 2:
        a, b = (out[n] for n in names)
        report["between_splits_note_chars_ks"] = ks_two_sample([len(r["note"]) for r in a], [len(r["note"]) for r in b])
    return out, report


def parse_splits(text: str) -> Dict[str, int]:
    splits = {}
    for part in text.split(","):
        name, n = part.split("=")
        if name not in ("calibration", "test"):
            raise SystemExit(f"split names are calibration and test, got {name!r}")
        splits[name] = int(n)
    return splits


def write_new_jsonl(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["asclepius", "file"])
    p.add_argument("--input", type=Path, help="file mode: a JSONL of records")
    p.add_argument("--hf-dataset", default=HF_DATASET)
    p.add_argument("--test", type=Path, default=C.DEFAULT_DATA, help="the original test set, for the task mix")
    p.add_argument("--used-ids", type=Path, default=USED_IDS)
    p.add_argument("--filters", choices=["original", "test-shape"], default="original")
    p.add_argument("--outside-training-range", action="store_true",
                   help=f"only patients with id above {C.TRAINING_ID_MAX}, beyond the selector's training range")
    p.add_argument("--min-patient-id", type=int)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n", type=int, help="single set: number of patients")
    p.add_argument("--out", type=Path, help="single set: output file")
    p.add_argument("--splits", help="several sets drawn together, e.g. calibration=500,test=300")
    p.add_argument("--prefix", type=Path, help="with --splits: output files are <prefix><split>.jsonl")
    p.add_argument("--lock", action="store_true", help=f"with --splits: pin the sets in {C.FRESH_LOCK.name}")
    p.add_argument("--lock-path", type=Path, default=C.FRESH_LOCK)
    args = p.parse_args(argv)

    if args.splits:
        if args.prefix is None:
            raise SystemExit("--splits needs --prefix")
        splits = parse_splits(args.splits)
        outputs = {name: Path(f"{args.prefix}{name}.jsonl") for name in splits}
    else:
        if args.n is None or args.out is None:
            raise SystemExit("give --n and --out for one set, or --splits and --prefix for several")
        splits, outputs = {"calibration": args.n}, {"calibration": args.out}
    for path in list(outputs.values()) + ([args.lock_path] if args.lock else []):
        if path.exists():
            raise SystemExit(f"{path} exists; sets and locks are never overwritten")
    if not args.used_ids.exists():
        raise SystemExit(f"missing {args.used_ids}: run scripts/calib_import.sh first")
    used = set(args.used_ids.read_text().split())
    if not args.test.exists():
        raise SystemExit(f"missing {args.test}: the original test set is needed for its task mix")
    test = C.load_records(args.test)
    if not test:
        raise SystemExit(f"{args.test} is empty")
    min_pid = args.min_patient_id if args.min_patient_id is not None else (
        C.TRAINING_ID_MAX + 1 if args.outside_training_range else None)
    if args.outside_training_range and max(int(r["patient_id"]) for r in test) > C.TRAINING_ID_MAX:
        raise SystemExit("the original test set has ids above the assumed training range; check TRAINING_ID_MAX")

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

    sets, report = build(rows, test, used, splits, args.seed, args.filters, min_pid)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    files = {}
    for name, path in outputs.items():
        write_new_jsonl(path, sets[name])
        files[name] = {"path": os.path.relpath(path.resolve(), C.REPO_ROOT), "sha256": C.sha256_file(path),
                       "patients": len(sets[name])}
    manifest = {"created_utc": created, "source": source, "seed": args.seed, "sets": files,
                "original_test_sha256": C.sha256_file(args.test), "used_ids_sha256": C.sha256_file(args.used_ids),
                "prepare_script_sha256": C.sha256_file(PREPARE_SCRIPT) if PREPARE_SCRIPT.exists() else None, **report}
    first = next(iter(outputs.values()))
    manifest_path = first.with_name((f"{args.prefix.name}sets" if args.splits else first.name) + ".manifest.json")
    C.write_json_new(manifest_path, manifest)
    if args.lock:
        C.write_json_new(args.lock_path, {"created_utc": created, "manifest": os.path.relpath(manifest_path.resolve(), C.REPO_ROOT),
                                          "sets": files})
    print(json.dumps({"sets": files, "eligible_patients": report["eligible_patients"], "dropped": report["dropped"],
                      "between_splits_note_chars_ks": report.get("between_splits_note_chars_ks")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

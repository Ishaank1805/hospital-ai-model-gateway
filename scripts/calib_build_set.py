#!/usr/bin/env python3
"""Build Direction 3's calibration set: patients the selector never saw, drawn like the test set.

The guarantee only carries over to patients drawn the same way as the calibration patients, so the
set matches the test set on what can be checked: the same three tasks in the same proportions, one
question per patient, notes within the test set's length range. A sidecar manifest records the
filters, the seed, the hashes, and how closely the result matches the test set.

  python scripts/calib_build_set.py asclepius --n 500 --out data/calibration_asclepius.jsonl
  python scripts/calib_build_set.py file --input prepared.jsonl --n 500 --out data/calibration_prepared.jsonl

`asclepius` downloads the source dataset with the `datasets` library (run it where the internet is
reachable, such as a login node). `file` takes records already prepared, for example by re-running
the original ishaan@fb933ed preparation script (copied to ported/ by calib_import.sh) into a scratch
directory, which reproduces its filters exactly.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selqa_common as C  # noqa: E402

USED_IDS = C.REPO_ROOT / "data" / "selector_used_patient_ids.txt"
HF_DATASET = "starmpcc/Asclepius-Synthetic-Clinical-Notes"
FIELDS = ("patient_id", "task", "question", "answer", "note")
SEED = 20261105


def quantiles(values: Sequence[float], qs=(0.1, 0.5, 0.9)) -> List[float]:
    s = sorted(values)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs]


def ks_two_sample(a: Sequence[float], b: Sequence[float]) -> Dict:
    a, b = sorted(a), sorted(b)
    i = j = 0
    d = 0.0
    for x in sorted(set(a) | set(b)):
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    ne = len(a) * len(b) / (len(a) + len(b))
    p = min(1.0, 2 * math.exp(-2 * ne * d * d))  # asymptotic two-sided p-value
    return {"statistic": round(d, 4), "approx_p": round(p, 4)}


def build(rows: Iterable[dict], test: Sequence[dict], used: set, n: int, seed: int) -> (List[dict], Dict):
    tasks = collections.Counter(r["task"] for r in test)
    lengths = [len(r["note"]) for r in test]
    lo, hi = min(lengths), max(lengths)
    test_ids = {r["patient_id"] for r in test}
    by_patient: Dict[str, List[dict]] = collections.defaultdict(list)
    seen = dropped_used = dropped_task = dropped_length = 0
    for raw in rows:
        seen += 1
        missing = [f for f in FIELDS if f not in raw]
        if missing:
            raise SystemExit(f"source records lack {missing}; found fields {sorted(raw)}")
        rec = {f: raw[f] for f in FIELDS}
        rec["patient_id"] = str(rec["patient_id"])
        if rec["patient_id"] in used or rec["patient_id"] in test_ids:
            dropped_used += 1
        elif rec["task"] not in tasks:
            dropped_task += 1
        elif not lo <= len(rec["note"]) <= hi:
            dropped_length += 1
        else:
            by_patient[rec["patient_id"]].append(rec)
    rng = random.Random(seed)
    one_each = [rng.choice(sorted(recs, key=lambda r: (r["task"], r["question"]))) for _, recs in sorted(by_patient.items())]
    pools: Dict[str, List[dict]] = collections.defaultdict(list)
    for rec in one_each:
        pools[rec["task"]].append(rec)
    # Quotas proportional to the test set's task mix, largest remainders first, summing to n.
    exact = {t: n * c / len(test) for t, c in tasks.items()}
    quota = {t: int(v) for t, v in exact.items()}
    for t in sorted(exact, key=lambda t: exact[t] - quota[t], reverse=True)[: n - sum(quota.values())]:
        quota[t] += 1
    chosen = []
    for t in sorted(quota):
        if len(pools[t]) < quota[t]:
            raise SystemExit(f"only {len(pools[t])} eligible patients for {t!r}, need {quota[t]}")
        chosen += rng.sample(sorted(pools[t], key=lambda r: r["patient_id"]), quota[t])
    rng.shuffle(chosen)
    report = {
        "source_records": seen, "dropped_used_or_test": dropped_used, "dropped_task": dropped_task,
        "dropped_length": dropped_length, "eligible_patients": len(one_each),
        "filters": {"tasks": sorted(tasks), "note_chars": [lo, hi], "one_question_per_patient": True},
        "task_counts": {"calibration": dict(collections.Counter(r["task"] for r in chosen)), "test": dict(tasks)},
        "note_chars_q10_q50_q90": {"calibration": quantiles([len(r["note"]) for r in chosen]), "test": quantiles(lengths)},
        "note_chars_ks": ks_two_sample([len(r["note"]) for r in chosen], lengths),
    }
    return chosen, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["asclepius", "file"])
    p.add_argument("--input", type=Path, help="file mode: a JSONL of prepared records")
    p.add_argument("--hf-dataset", default=HF_DATASET)
    p.add_argument("--test", type=Path, default=C.DEFAULT_DATA)
    p.add_argument("--used-ids", type=Path, default=USED_IDS)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"{args.out} exists; calibration sets are never overwritten")
    if not args.used_ids.exists():
        raise SystemExit(f"missing {args.used_ids}: run scripts/calib_import.sh first")
    used = set(args.used_ids.read_text().split())
    test = C.load_records(args.test)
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

    chosen, report = build(rows, test, used, args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", encoding="utf-8") as f:
        for rec in chosen:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {"source": source, "seed": args.seed, "n": len(chosen), "sha256": C.sha256_file(args.out),
                "test_sha256": C.sha256_file(args.test), "used_ids_sha256": C.sha256_file(args.used_ids), **report}
    C.write_json_new(args.out.with_name(args.out.name + ".manifest.json"), manifest)
    print(json.dumps({k: manifest[k] for k in ("n", "eligible_patients", "task_counts", "note_chars_ks")}, indent=2))
    ks = report["note_chars_ks"]
    if ks["approx_p"] < 0.05:
        print(f"WARNING: note lengths differ from the test set (KS {ks['statistic']}, p ~ {ks['approx_p']}); "
              "the guarantee assumes calibration and test patients are drawn alike", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

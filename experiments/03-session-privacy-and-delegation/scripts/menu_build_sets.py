#!/usr/bin/env python3
"""Build the question sets for the disclosure-menu study (docs/prereg_menu.md).

Four question types from the same Asclepius notes: a fact about the patient (Question Answering), a
timeline (Temporal Information Extraction), how two facts relate (Relation Extraction) and terminology
(Abbreviation Expansion, whose answers come from medical knowledge rather than the note). No answer-
alignment filter, so grounding varies; every question records its grounding score and whether it
passes the original 80% filter. One question per patient. Notes of 100-4,000 characters, as originally.

Calibration and test patients are drawn together from IDs 21,097-110,000, so they are exchangeable;
the shift set comes from IDs above 110,000. Every patient the selector or an earlier study used is
excluded. The sets are pinned in data/menu_sets.lock.json. Nothing is overwritten.

  python scripts/menu_build_sets.py asclepius --lock
  python scripts/menu_build_sets.py file --input records.jsonl --lock     (same fields as Asclepius)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_build_set as B  # noqa: E402
import menu_common as M  # noqa: E402
import selqa_common as C  # noqa: E402

DEFAULT_SIZES = {"calibration": 600, "test": 200, "shift": 150}  # per question type
OUT_PREFIX = C.REPO_ROOT / "data" / "menu_"


def excluded_ids() -> Set[str]:
    """Every patient used anywhere before: the selector's data, both fresh sets, the wide sets."""
    ids: Set[str] = set()
    if C.USED_IDS.exists():
        ids |= set(C.USED_IDS.read_text().split())
    for lock in (C.FRESH_LOCK, C.WIDE_LOCK):
        if lock.exists():
            for info in json.loads(lock.read_text())["sets"].values():
                path = C.REPO_ROOT / info["path"]
                if path.exists():
                    ids |= {r["patient_id"] for r in C.load_records(path)}
    return ids


def build(rows: Iterable[dict], excluded: Set[str], sizes: Dict[str, int], seed: int, pipeline=None) -> (Dict[str, List[dict]], Dict):
    pipeline = pipeline or B.load_original_pipeline()
    lo, hi = B.ORIGINAL_NOTE_CHARS
    dropped = collections.Counter()
    pools: Dict[str, Dict[str, Dict[str, List[dict]]]] = {"main": collections.defaultdict(lambda: collections.defaultdict(list)),
                                                          "shift": collections.defaultdict(lambda: collections.defaultdict(list))}
    seen = 0
    for raw in rows:
        seen += 1
        missing = [f for f in B.FIELDS if f not in raw]
        if missing:
            raise SystemExit(f"source records lack {missing}; found fields {sorted(raw)}")
        rec = {f: raw[f] for f in B.FIELDS}
        rec["patient_id"] = str(rec["patient_id"])
        qtype = M.qtype_of(rec["task"])
        if qtype is None:
            dropped["task"] += 1
            continue
        if rec["patient_id"] in excluded:
            dropped["used_before"] += 1
            continue
        if not lo <= len(rec["note"]) <= hi:
            dropped["length"] += 1
            continue
        pid = int(rec["patient_id"])
        band = "main" if M.BAND_MAIN[0] <= pid <= M.BAND_MAIN[1] else "shift" if pid >= M.BAND_SHIFT[0] else None
        if band is None:
            dropped["id_range"] += 1
            continue
        rec["qtype"] = qtype
        rec["grounding"] = M.grounding(rec["answer"], rec["note"])
        rec["passes_original_filter"] = pipeline.extract_gold_spans(rec["note"], rec["question"], rec["answer"],
                                                                    min_recall=B.ORIGINAL_MIN_RECALL) is not None
        pools[band][qtype][rec["patient_id"]].append(rec)

    rng = random.Random(seed)
    taken: Set[str] = set()
    out: Dict[str, List[dict]] = {name: [] for name in sizes}
    available = {}
    for band, names in (("main", [n for n in ("calibration", "test") if n in sizes]), ("shift", [n for n in ("shift",) if n in sizes])):
        # Scarcest type first, so it is not starved by patients who also have other types.
        for qtype in sorted(M.QTYPE_ORDER, key=lambda q: (len(pools[band][q]), q)):
            candidates = sorted(pid for pid in pools[band][qtype] if pid not in taken)
            available[f"{band}:{qtype}"] = len(candidates)
            need = sum(sizes[n] for n in names)
            if len(candidates) < need:
                raise SystemExit(f"only {len(candidates)} eligible patients for {qtype} in the {band} band, need {need}")
            drawn = rng.sample(candidates, need)
            taken |= set(drawn)
            start = 0
            for name in names:
                for pid in drawn[start:start + sizes[name]]:
                    out[name].append(rng.choice(sorted(pools[band][qtype][pid], key=lambda r: r["question"])))
                start += sizes[name]
    for name in out:
        rng.shuffle(out[name])

    def describe(recs: Sequence[dict]) -> Dict:
        g = [r["grounding"] for r in recs if r["grounding"] is not None]
        return {"patients": len(recs), "qtypes": dict(collections.Counter(r["qtype"] for r in recs)),
                "grounding_q10_q50_q90": B.quantiles(g), "passes_original_filter": M.mean([1.0 if r["passes_original_filter"] else 0.0 for r in recs]),
                "grounding_by_qtype": {q: M.mean([r["grounding"] for r in recs if r["qtype"] == q and r["grounding"] is not None])
                                       for q in M.QTYPE_ORDER},
                "note_chars_q10_q50_q90": B.quantiles([len(r["note"]) for r in recs]), "patient_ids": B.id_summary(recs)}

    report = {"source_records": seen, "dropped": dict(dropped), "eligible_by_band_and_type": available,
              "filters": {"tasks": sorted(M.QTYPES), "note_chars": [lo, hi], "answer_alignment_filter": False,
                          "bands": {"main": list(M.BAND_MAIN), "shift": list(M.BAND_SHIFT)}, "one_question_per_patient": True},
              "sizes_per_type": sizes, "splits": {name: describe(recs) for name, recs in out.items()}}
    if "calibration" in out and "test" in out:
        report["calibration_vs_test_note_chars_ks"] = B.ks_two_sample([len(r["note"]) for r in out["calibration"]],
                                                                      [len(r["note"]) for r in out["test"]])
    return out, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["asclepius", "file"])
    p.add_argument("--input", type=Path)
    p.add_argument("--hf-dataset", default=B.HF_DATASET)
    p.add_argument("--calibration", type=int, default=DEFAULT_SIZES["calibration"], help="patients per question type")
    p.add_argument("--test", type=int, default=DEFAULT_SIZES["test"])
    p.add_argument("--shift", type=int, default=DEFAULT_SIZES["shift"])
    p.add_argument("--seed", type=int, default=M.SEED)
    p.add_argument("--prefix", type=Path, default=OUT_PREFIX)
    p.add_argument("--lock", action="store_true")
    p.add_argument("--lock-path", type=Path, default=M.MENU_LOCK)
    args = p.parse_args(argv)

    sizes = {"calibration": args.calibration, "test": args.test, "shift": args.shift}
    outputs = {name: Path(f"{args.prefix}{name}.jsonl") for name in sizes}
    for path in list(outputs.values()) + ([args.lock_path] if args.lock else []):
        if path.exists():
            raise SystemExit(f"{path} exists; sets and locks are never overwritten")
    if args.mode == "file":
        if args.input is None:
            raise SystemExit("file mode needs --input")
        rows: Iterable[dict] = C.read_jsonl(args.input)
        source = {"mode": "file", "input": str(args.input), "sha256": C.sha256_file(args.input)}
    else:
        from datasets import load_dataset

        ds = load_dataset(args.hf_dataset, split="train")
        rows = iter(ds)
        source = {"mode": "asclepius", "hf_dataset": args.hf_dataset, "fingerprint": getattr(ds, "_fingerprint", None),
                  "rows": len(ds)}
    excluded = excluded_ids()
    sets, report = build(rows, excluded, sizes, args.seed)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    files = {}
    for name, path in outputs.items():
        B.write_new_jsonl(path, sets[name])
        files[name] = {"path": os.path.relpath(path.resolve(), C.REPO_ROOT), "sha256": C.sha256_file(path),
                       "patients": len(sets[name])}
    manifest_path = Path(f"{args.prefix}sets.manifest.json")
    C.write_json_new(manifest_path, {"created_utc": created, "source": source, "seed": args.seed, "sets": files,
                                     "excluded_patients": len(excluded),
                                     "prepare_script_sha256": C.sha256_file(B.PREPARE_SCRIPT) if B.PREPARE_SCRIPT.exists() else None,
                                     **report})
    if args.lock:
        C.write_json_new(args.lock_path, {"created_utc": created, "manifest": os.path.relpath(manifest_path.resolve(), C.REPO_ROOT),
                                          "sets": files})
    print(json.dumps({"sets": files, "dropped": report["dropped"],
                      "grounding_by_qtype": report["splits"]["calibration"]["grounding_by_qtype"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

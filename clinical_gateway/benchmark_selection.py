"""Local evidence selection and clearly labeled historical PubMedBERT comparisons."""
import argparse
import csv
from dataclasses import asdict
import hashlib
from pathlib import Path
import statistics
import time

from .contracts import Span
from .metrics import span_metrics
from .reporting import manifest, read_jsonl, write_report, file_hashes
from .selection import FullSelector, LexicalSelector, LayaSelector, PubMedBertSelector, select_ranked


def summarize(rows):
    fields = ("precision", "recall", "f1", "char_reduction_pct", "token_reduction_pct", "latency_ms", "empty", "budget_exceeded")
    summary = {}
    for method in sorted({row["method"] for row in rows}):
        records = [row for row in rows if row["method"] == method]
        summary[method] = {field: statistics.mean(row[field] for row in records) for field in fields}
        summary[method]["patients"] = len(records)
        summary[method]["by_task"] = {
            task: {field: statistics.mean(row[field] for row in records if row["task"] == task) for field in fields}
            for task in sorted({row["task"] for row in records})}
    return summary


def historical_comparison(rows, path):
    archive = list(csv.DictReader(Path(path).open()))
    archived = {str(row["patient_id"]): row for row in archive if row["method"] == "4_Learned_Task_Selector"}
    laya_rows = [row for row in rows if row["method"] == "laya"]
    matched = [(row, archived[str(row["patient_id"])]) for row in laya_rows if str(row["patient_id"]) in archived]
    return {"status": "historical_predictions_only_not_fresh_inference", "matched_patients": len(matched),
            "archive_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "pubmedbert": {field: statistics.mean(float(old[field]) for _, old in matched) if matched else None
                           for field in ("precision", "recall", "f1", "reduction_pct")},
            "laya": {field: statistics.mean(new[field] for new, _ in matched) if matched else None
                     for field in ("precision", "recall", "f1", "char_reduction_pct")},
            "limitations": "Original trained weights unavailable; archived baseline has different token-budget behavior and no reproducible latency measurement."}


def stratified_limit(records, limit):
    if limit is None:
        return records
    if limit <= 0:
        raise ValueError("limit must be positive")
    groups = {task: [r for r in records if r["task"] == task] for task in sorted({r["task"] for r in records})}
    selected = []
    while len(selected) < min(limit, len(records)):
        for group in groups.values():
            if group and len(selected) < limit:
                selected.append(group.pop(0))
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/selector_test.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", default=["full_note", "lexical", "laya"])
    parser.add_argument("--laya-path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint", default="checkpoints/task_selector")
    parser.add_argument("--tokenizer", default=".cache/qa_tokenizer")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.token_budget <= 0 or args.threads <= 0:
        parser.error("token-budget and threads must be positive")
    if args.threads != 1:
        parser.error("CPU model runs are limited to one thread for this workstation")
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from .thermal import ThermalGuard
    from .gpu_runtime import GPUExecutionGuard
    guard = ThermalGuard() if args.device == "cpu" else GPUExecutionGuard()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    counter = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    records = stratified_limit(read_jsonl(args.dataset), args.limit)
    if not records:
        parser.error("dataset is empty")
    rows, failures, cold = [], [], {}
    run_manifest = manifest(args.dataset, vars(args))
    run_manifest["requested_patients"] = len(records)
    run_manifest["tokenizer"] = {"path": args.tokenizer, "class": type(tokenizer).__name__, "files": file_hashes(args.tokenizer)}
    if args.laya_path:
        run_manifest["laya_weights_sha256"] = hashlib.sha256((Path(args.laya_path) / "model.safetensors").read_bytes()).hexdigest()
        run_manifest["laya_configuration_files"] = file_hashes(args.laya_path)
    for name in args.methods:
        start = time.perf_counter()
        if name == "full_note":
            selector = FullSelector(counter)
        elif name == "lexical":
            selector = LexicalSelector(counter)
        elif name == "laya":
            guard.before_step()
            selector = LayaSelector(counter, model_path=args.laya_path, threshold=args.threshold, thermal_guard=guard, device=args.device)
        elif name == "pubmedbert_fresh":
            selector = PubMedBertSelector(args.checkpoint, counter)
        else:
            parser.error(f"Unknown method: {name}")
        cold[name] = (time.perf_counter() - start) * 1000
        selector.select("No fever.", "Is fever present?", "Question Answering", args.token_budget)
        for index, record in enumerate(records):
            start = time.perf_counter()
            try:
                result = selector.select(record["note"], record["question"], record["task"], args.token_budget)
                elapsed = (time.perf_counter() - start) * 1000
                metrics = span_metrics(result.spans, [Span(*s) for s in record["gold_spans"]], len(record["note"]))
                original_tokens = counter(record["note"])
                rows.append({"patient_id": record["patient_id"], "task": record["task"], "method": name,
                             **metrics, "char_reduction_pct": 100 * (1 - len(result.text) / max(1, len(record["note"]))),
                             "token_reduction_pct": 100 * (1 - result.token_count / max(1, original_tokens)),
                             "input_tokens": original_tokens, "selected_tokens": result.token_count,
                             "latency_ms": elapsed, "empty": not bool(result.text),
                             "budget_exceeded": result.token_count > args.token_budget,
                             "selection": asdict(result)})
            except (ValueError, RuntimeError) as error:
                from .thermal import ThermalError
                if isinstance(error, ThermalError):
                    raise
                failures.append({"patient_id": record["patient_id"], "method": name, "error": str(error)})
            if name == "laya" or (index + 1) % 10 == 0 or index + 1 == len(records):
                payload = {"manifest": run_manifest, "initialization_ms": cold, "summary": summarize(rows),
                           "failures": failures, "rows": rows,
                           "thermal": guard.stats(),
                           "requested": len(records) * len(args.methods), "succeeded": len(rows), "failed": len(failures),
                           "finished": name == args.methods[-1] and index + 1 == len(records),
                           "complete": name == args.methods[-1] and index + 1 == len(records) and not failures}
                if Path(args.dataset).name == "selector_test.jsonl":
                    payload["historical_comparison"] = historical_comparison(rows, "baselines/reports/selector_evaluation_results.csv")
                write_report(args.output, payload)
                print(f"{name}: {index + 1}/{len(records)}, failures={len(failures)}", flush=True)
        del selector


if __name__ == "__main__":
    from .thermal import exclusive_model_run
    with exclusive_model_run():
        main()

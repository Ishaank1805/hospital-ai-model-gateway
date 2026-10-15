"""Matched privacy evaluation; silver annotations support recall, not precision."""
import argparse
import re
import statistics
import time

from .contracts import Span
from .metrics import span_metrics, exact_span_metrics
from .privacy import make_privacy
from .reporting import manifest, read_jsonl, write_report

PROFILE_TYPES = {"patient_name": "PERSON", "last_name": "PERSON", "mrn": "MRN",
                 "physician": "PERSON", "relative_name": "PERSON", "phone": "PHONE_NUMBER",
                 "hospital_ward": "LOCATION"}


def profile_annotations(record):
    text = record["llm_injected_note"]
    spans = []
    for key, label in PROFILE_TYPES.items():
        value = record.get("synthetic_profile", {}).get(key)
        if isinstance(value, str) and value.strip():
            for match in re.finditer(re.escape(value.strip()), text, re.IGNORECASE):
                spans.append(Span(match.start(), match.end(), label))
    # Keep longest matching identifiers; surname matches must not duplicate full names.
    selected = []
    for span in sorted(spans, key=lambda s: (-(s.end - s.start), s.start)):
        if not any(s.start <= span.start and span.end <= s.end for s in selected):
            selected.append(span)
    return sorted(selected)


def evaluate_record(record, adapter):
    exhaustive = "phi_spans" in record
    text = record["note"] if exhaustive else record["llm_injected_note"]
    gold = [Span(*s) for s in record["phi_spans"]] if exhaustive else profile_annotations(record)
    start = time.perf_counter()
    result = adapter.redact(text, record.get("synthetic_profile", {}))
    elapsed = (time.perf_counter() - start) * 1000
    metrics = span_metrics(result.spans, gold, len(text))
    exact = exact_span_metrics(result.spans, gold)
    known = [text[s.start:s.end] for s in gold]
    residual = sum(bool(re.search(re.escape(value), result.text, re.IGNORECASE)) for value in known)
    covered = {i for span in result.spans for i in range(span.start, span.end)}
    partial = sum(any(i not in covered and not text[i].isspace() for i in range(s.start, s.end)) for s in gold)
    protected = record.get("protected_clinical_text", [])
    row = {"patient_id": record["patient_id"], "method": result.method,
           "annotation_quality": "exact_synthetic" if exhaustive else "silver_profile_matches",
           "precision": metrics["precision"] if exhaustive else None,
           "recall": metrics["recall"], "f1": metrics["f1"] if exhaustive else None,
           "exact_entity_recall": exact["recall"],
           "exact_entity_precision": exact["precision"] if exhaustive else None,
           "exact_entity_f1": exact["f1"] if exhaustive else None,
           "known_identifier_residual_rate": residual / len(known) if known else 0,
           "known_identifier_count": len(known), "known_identifiers_remaining": residual,
           "partially_unredacted_identifier_rate": partial / len(gold) if gold else 0,
           "clinical_text_preservation": sum(value in result.text for value in protected) / len(protected) if protected else None,
           "latency_ms": elapsed, "input_chars": len(text), "output_chars": len(result.text),
           "per_type_recall": {label: span_metrics(result.spans, [s for s in gold if s.label == label], len(text))["recall"]
                               for label in sorted({s.label for s in gold})}}
    return row


def paired_summary(rows, methods):
    successful = [{r["patient_id"] for r in rows if r["method"] == method} for method in methods]
    common = set.intersection(*successful) if successful else set()
    fields = ("precision", "recall", "f1", "partially_unredacted_identifier_rate", "clinical_text_preservation", "latency_ms")
    return {"patient_ids": sorted(common), "patients": len(common), "methods": {
        method: {field: statistics.mean(r[field] for r in rows if r["method"] == method and r["patient_id"] in common and r.get(field) is not None)
                 if any(r.get(field) is not None for r in rows if r["method"] == method and r["patient_id"] in common) else None
                 for field in fields} for method in methods}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--methods", nargs="+", default=["original_profile_assisted", "original_regex_only", "presidio_stock", "presidio_clinical", "pydeid"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--laya-path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    records = read_jsonl(args.dataset)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("limit must be positive")
        records = records[:args.limit]
    if not records:
        parser.error("dataset is empty")
    rows, summaries = [], {}
    for name in args.methods:
        start = time.perf_counter()
        adapter = make_privacy(name, model_path=args.laya_path, device=args.device, threshold=args.threshold) if name == "laya" else make_privacy(name)
        cold_ms = (time.perf_counter() - start) * 1000
        adapter.redact("Warmup: no fever. Takes 0.5 mg daily.")
        current, failures = [], []
        for record in records:
            try:
                current.append(evaluate_record(record, adapter))
            except (ValueError, RuntimeError) as error:
                failures.append({"patient_id": record["patient_id"], "method": name, "error": str(error)})
        rows.extend(current)
        fields = ("precision", "recall", "f1", "exact_entity_recall", "known_identifier_residual_rate", "partially_unredacted_identifier_rate", "clinical_text_preservation", "latency_ms")
        summaries[name] = {field: statistics.mean(r[field] for r in current if r[field] is not None)
                           if any(r[field] is not None for r in current) else None for field in fields}
        total = sum(r["known_identifier_count"] for r in current)
        summaries[name].update({"patients": len(current), "failed_patients": len(failures), "failures": failures, "initialization_ms": cold_ms,
                               "micro_known_identifier_residual_rate": sum(r["known_identifiers_remaining"] for r in current) / total if total else 0})
        print(f"{name}: {summaries[name]}", flush=True)
    write_report(args.output, {"manifest": manifest(args.dataset, vars(args)), "summary": summaries,
                               "paired_common_success": paired_summary(rows, args.methods), "rows": rows, "complete": True})


if __name__ == "__main__":
    main()

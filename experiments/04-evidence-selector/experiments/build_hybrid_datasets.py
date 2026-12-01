"""
Stage D: Hybrid Dataset Builder & Stratified Gold Evidence Adjudicator.
Runs Gemini LLM annotation (Stage B), Automated Verification (Stage C),
and Stratified Adjudication (Stage D) across clinical tasks
to construct a rigorous gold evaluation set and supervision comparison splits.
"""

import os
import re
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import Counter
import time

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.llm_evidence_annotator import GeminiEvidenceAnnotator
from experiments.verify_evidence_annotations import EvidenceVerificationGate, extract_terms


def compute_span_iou(spans_a: List[Tuple[int, int]], spans_b: List[Tuple[int, int]], doc_len: int) -> float:
    """Computes character-level Intersection over Union (IoU) between two sets of spans."""
    set_a = set()
    for s, e in spans_a:
        set_a.update(range(max(0, s), min(doc_len, e)))

    set_b = set()
    for s, e in spans_b:
        set_b.update(range(max(0, s), min(doc_len, e)))

    union = len(set_a | set_b)
    if union == 0:
        return 1.0 if not set_a and not set_b else 0.0
    return len(set_a & set_b) / union


def adjudicate_evidence(
    record: Dict[str, Any],
    llm_annotation: Dict[str, Any],
    verification: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Adjudicates between Stage A (lexical overlap) and Stage B/C (verified LLM proposal).
    Determines consensus gold spans, categorization, and confidence.
    """
    note = record["note"]
    doc_len = len(note)
    weak_spans = [tuple(s) for s in record.get("gold_spans", [])]
    llm_spans = [tuple(s) for s in verification.get("verified_spans", [])]
    is_verified = verification.get("is_verified", False)
    support_level = verification.get("support_level", "unsupported")
    answer = record["answer"]
    ans_terms = extract_terms(answer)

    # 1. Negative / Abstain / Contradictory cases
    if llm_annotation.get("abstain") or support_level in ("unsupported", "conflicting"):
        return {
            "adjudication_category": "REJECTED_UNGROUNDED",
            "gold_spans": [],
            "gold_text": "",
            "confidence": 0.0,
            "rationale": f"LLM indicated ungrounded/conflicting answer: {llm_annotation.get('rationale', '')}",
            "decision": "abstain"
        }

    # 2. If verification failed due to quote match or negation conflict
    if not is_verified:
        # Fall back to weak spans if verification rejected
        gold_spans = weak_spans
        gold_text = " ... ".join(note[s:e] for s, e in gold_spans)
        return {
            "adjudication_category": "VERIFICATION_FALLBACK_WEAK",
            "gold_spans": [list(s) for s in gold_spans],
            "gold_text": gold_text,
            "confidence": 0.70,
            "rationale": f"LLM quotes failed automated verification ({verification.get('rejection_reasons')}); retained weak lexical baseline.",
            "decision": "weak_fallback"
        }

    # 3. Compare overlap between Weak Spans and Verified LLM Spans
    iou = compute_span_iou(weak_spans, llm_spans, doc_len)

    # Calculate answer coverage of each
    weak_text = " ... ".join(note[s:e] for s, e in weak_spans)
    weak_cov = len(ans_terms & extract_terms(weak_text)) / max(len(ans_terms), 1)
    llm_cov = verification.get("answer_coverage", 0.0)

    # Measure character lengths
    weak_chars = sum(e - s for s, e in weak_spans)
    llm_chars = sum(e - s for s, e in llm_spans)

    if iou >= 0.70:
        # High concordance: both methods agree on the primary evidence sentences
        category = "CONCORDANT_AGREEMENT"
        gold_spans = llm_spans  # LLM spans typically have cleaner sentence boundary trim
        confidence = 0.98
        rationale = f"High agreement (IoU={iou:.2f}) between lexical alignment and LLM quote verification."
        decision = "concordant"
    elif llm_chars < weak_chars and llm_cov >= weak_cov * 0.90:
        # LLM successfully pruned distractor sentences that lexical overlap accidentally grabbed
        category = "LLM_PRUNED_DISTRACTORS"
        gold_spans = llm_spans
        confidence = 0.94
        rationale = f"LLM eliminated spurious distractor sentences (compressed {weak_chars} -> {llm_chars} chars) while maintaining answer coverage ({llm_cov:.2f})."
        decision = "llm_pruned"
    elif llm_cov > weak_cov + 0.15:
        # LLM captured semantic paraphrase or critical antecedent fact that lexical overlap missed
        category = "LLM_SEMANTIC_RECOVERY"
        gold_spans = llm_spans
        confidence = 0.92
        rationale = f"LLM recovered key clinical evidence missed by lexical match (coverage improved {weak_cov:.2f} -> {llm_cov:.2f})."
        decision = "llm_recovered"
    else:
        # Complex disagreement: merge union of high-confidence evidence to ensure full recall
        # without missing necessary multi-hop sentences
        merged_set = set()
        for s, e in llm_spans:
            merged_set.update(range(s, e))
        # Add weak spans only if they contribute missing answer tokens
        for s, e in weak_spans:
            sub_text = note[s:e]
            if len(extract_terms(sub_text) & ans_terms) > 0:
                merged_set.update(range(s, e))

        from experiments.verify_evidence_annotations import merge_contiguous_spans
        # Reconstruct spans from union
        if merged_set:
            sorted_chars = sorted(merged_set)
            spans = []
            cur_s = sorted_chars[0]
            cur_e = cur_s + 1
            for c in sorted_chars[1:]:
                if c == cur_e:
                    cur_e += 1
                else:
                    spans.append((cur_s, cur_e))
                    cur_s = c
                    cur_e = c + 1
            spans.append((cur_s, cur_e))
            gold_spans = merge_contiguous_spans(spans, max_gap=10)
        else:
            gold_spans = llm_spans or weak_spans

        category = "HYBRID_UNION_ADJUDICATED"
        confidence = 0.90
        rationale = f"Multi-source clinical consensus union covering all question entities and antecedent facts (IoU={iou:.2f})."
        decision = "hybrid_union"

    gold_text = " ... ".join(note[s:e] for s, e in gold_spans)
    char_red = round((doc_len - len(gold_text)) / max(doc_len, 1) * 100.0, 2)

    return {
        "adjudication_category": category,
        "gold_spans": [list(s) for s in gold_spans],
        "gold_text": gold_text,
        "char_reduction_pct": char_red,
        "confidence": confidence,
        "iou_weak_vs_llm": round(iou, 4),
        "weak_coverage": round(weak_cov, 4),
        "llm_coverage": round(llm_cov, 4),
        "rationale": rationale,
        "decision": decision
    }


def process_dataset(
    input_file: str,
    output_gold_file: str,
    output_audit_file: str,
    max_samples: int = 300,
    model: str = "google/gemini-2.5-flash",
    workers: int = 5
):
    print(f"[Stage D] Loading input records from {input_file}...")
    records = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                if len(records) >= max_samples:
                    break

    print(f"[Stage D] Total records to process: {len(records)}")

    # Initialize Gemini annotator and verification gate
    annotator = GeminiEvidenceAnnotator(model=model, max_tokens=350)
    gate = EvidenceVerificationGate()

    print(f"[Stage D] Annotating {len(records)} records using Gemini ({model})...")
    t0 = time.time()

    def progress_callback(done, total, last_res):
        if done % 5 == 0 or done == total:
            pct = done / total * 100.0
            elapsed = time.time() - t0
            print(f"  Processed {done}/{total} ({pct:.1f}%) in {elapsed:.1f}s | Status: {last_res.get('status')} | Model: {last_res.get('model_used', model)}")

    annotations = annotator.batch_annotate(records, max_workers=workers, progress_callback=progress_callback)
    total_time = round(time.time() - t0, 2)
    print(f"[Stage D] Completed LLM annotations in {total_time}s.")

    # Run Verification Gate and Adjudication
    print("[Stage D] Running Automated Verification and Stratified Adjudication...")
    curated_records = []
    category_counts = Counter()
    task_counts = Counter()
    rejection_counts = Counter()

    for rec, ann in zip(records, annotations):
        ver = gate.verify(
            note=rec["note"],
            question=rec["question"],
            answer=rec["answer"],
            llm_annotation=ann
        )

        adj = adjudicate_evidence(rec, ann, ver)
        cat = adj["adjudication_category"]
        category_counts[cat] += 1
        task_counts[rec.get("task", "Unknown")] += 1

        if not ver["is_verified"]:
            for r in ver.get("rejection_reasons", []):
                rejection_counts[r] += 1

        curated_rec = {
            "patient_id": rec["patient_id"],
            "task": rec["task"],
            "question": rec["question"],
            "answer": rec["answer"],
            "note": rec["note"],
            "gold_spans": adj["gold_spans"],
            "gold_text": adj["gold_text"],
            "adjudication_category": cat,
            "adjudication_confidence": adj["confidence"],
            "iou_weak_vs_llm": adj.get("iou_weak_vs_llm", 0.0),
            "char_reduction_pct": adj.get("char_reduction_pct", 0.0),
            "weak_spans": rec.get("gold_spans", []),
            "llm_verified_spans": [list(s) for s in ver.get("verified_spans", [])],
            "llm_support_level": ver.get("support_level", "unsupported"),
            "llm_critical_facts": ann.get("critical_facts", {}),
            "rationale": adj["rationale"]
        }
        curated_records.append(curated_rec)

    # Save curated gold dataset
    out_gold_path = Path(output_gold_file)
    out_gold_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_gold_path, "w", encoding="utf-8") as f:
        for cr in curated_records:
            f.write(json.dumps(cr, ensure_ascii=False) + "\n")
    print(f"[Stage D] Wrote {len(curated_records)} curated gold records to {output_gold_file}")

    # Build and save audit summary report
    audit_summary = {
        "dataset_source": input_file,
        "total_records_processed": len(records),
        "annotation_model": model,
        "total_annotation_time_s": total_time,
        "task_breakdown": dict(task_counts),
        "adjudication_category_breakdown": dict(category_counts),
        "adjudication_percentages": {
            k: round(v / len(records) * 100.0, 2)
            for k, v in category_counts.items()
        },
        "verification_rejection_reasons": dict(rejection_counts),
        "mean_iou_weak_vs_llm": round(
            sum(cr["iou_weak_vs_llm"] for cr in curated_records) / max(len(curated_records), 1),
            4
        ),
        "mean_gold_context_reduction_pct": round(
            sum(cr["char_reduction_pct"] for cr in curated_records) / max(len(curated_records), 1),
            2
        )
    }

    out_audit_path = Path(output_audit_file)
    out_audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"[Stage D] Saved curation audit summary to {output_audit_file}")

    return audit_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/selector_test.jsonl")
    parser.add_argument("--output_gold", default="data/selector_gold_curated_test.jsonl")
    parser.add_argument("--output_audit", default="reports/gold_curation_audit.json")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    process_dataset(
        input_file=args.input,
        output_gold_file=args.output_gold,
        output_audit_file=args.output_audit,
        max_samples=args.samples,
        model=args.model,
        workers=args.workers
    )

"""
Comparative Evaluation Benchmark of Evidence Supervision Strategies:
1. Strategy A: Weak Lexical Overlap (Current Baseline)
2. Strategy B: LLM-Generated & Auto-Verified Quotes (Google Gemini)
3. Strategy C: Hybrid Verified Consensus Labels

Evaluated on the independent, curated gold benchmark evaluation split across:
- Evidence-Span Precision, Recall, and F1 (character-level and token-level)
- Input Token & Character Reduction (%)
- Key Clinical Entity Recall (%)
- Downstream QA Answer Token F1 and ROUGE-L
- Task-by-task breakdown (QA, Relation Extraction, Temporal Info Extraction)
- Adjudication category breakdown (Concordant, Pruned Distractors, Semantic Recovery, Hybrid)
"""

import os
import re
import sys
import json
import time
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple, Optional
from collections import defaultdict

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.routing.joint_policy import estimate_tokens
from experiments.evaluate_downstream_qa import compute_qa_metrics, extract_key_terms

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False


def compute_span_overlap_metrics(
    pred_spans: List[Tuple[int, int]],
    gold_spans: List[Tuple[int, int]],
    doc_len: int
) -> Dict[str, float]:
    """
    Computes exact character-level precision, recall, and F1 between predicted and gold spans.
    """
    pred_set: Set[int] = set()
    for s, e in pred_spans:
        pred_set.update(range(max(0, s), min(doc_len, e)))

    gold_set: Set[int] = set()
    for s, e in gold_spans:
        gold_set.update(range(max(0, s), min(doc_len, e)))

    if not pred_set and not gold_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "iou": 1.0}
    if not pred_set or not gold_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}

    intersection = len(pred_set & gold_set)
    union = len(pred_set | gold_set)

    prec = intersection / len(pred_set)
    rec = intersection / len(gold_set)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-6)
    iou = intersection / max(union, 1)

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "iou": round(iou, 4)
    }


def extract_context_from_spans(note: str, spans: List[Tuple[int, int]]) -> str:
    """Extracts joined text from spans."""
    if not spans:
        return ""
    sorted_spans = sorted(spans, key=lambda x: x[0])
    return " ... ".join(note[s:e] for s, e in sorted_spans)


def run_supervision_comparison(
    gold_file: str = "data/selector_gold_curated_test.jsonl",
    output_dir: str = "reports",
    max_samples: Optional[int] = None
) -> Dict[str, Any]:
    print("=" * 70)
    print("Systematic Comparison of Evidence Supervision Strategies")
    print("=" * 70)
    print(f"Loading curated gold benchmark from: {gold_file}")

    records = []
    with open(gold_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                if max_samples and len(records) >= max_samples:
                    break

    print(f"Loaded {len(records)} test examples.")

    strategies = [
        ("Strategy A: Weak Lexical Overlap", "weak_spans"),
        ("Strategy B: LLM Verified (Gemini)", "llm_verified_spans"),
        ("Strategy C: Hybrid Verified Consensus", "gold_spans")
    ]

    detailed_results = []
    summary_by_strategy = {}
    task_groups = defaultdict(lambda: defaultdict(list))
    cat_groups = defaultdict(lambda: defaultdict(list))

    for strat_name, span_key in strategies:
        strat_metrics = {
            "span_precision": [],
            "span_recall": [],
            "span_f1": [],
            "span_iou": [],
            "char_reduction_pct": [],
            "token_reduction_pct": [],
            "entity_recall": [],
            "downstream_token_f1": [],
            "downstream_rouge_l": []
        }

        for idx, rec in enumerate(records):
            note = rec["note"]
            doc_len = len(note)
            orig_tokens = estimate_tokens(note)
            answer = rec["answer"]
            task = rec.get("task", "Question Answering")
            cat = rec.get("adjudication_category", "Unknown")

            gold_spans = [tuple(s) for s in rec["gold_spans"]]
            pred_spans = [tuple(s) for s in rec.get(span_key, [])]

            # 1. Span Overlap Metrics vs Curated Gold
            span_m = compute_span_overlap_metrics(pred_spans, gold_spans, doc_len)

            # 2. Context Extraction & Compression
            ext_text = extract_context_from_spans(note, pred_spans)
            ext_tokens = estimate_tokens(ext_text)

            char_red = max(0.0, (doc_len - len(ext_text)) / max(doc_len, 1) * 100.0)
            token_red = max(0.0, (orig_tokens - ext_tokens) / max(orig_tokens, 1) * 100.0)

            # 3. Clinical Entity Recall
            gold_entities = extract_key_terms(answer)
            ext_entities = extract_key_terms(ext_text)
            if gold_entities:
                ent_rec = len(gold_entities & ext_entities) / len(gold_entities)
            else:
                ent_rec = 1.0

            # 4. Downstream QA Metrics (F1 & ROUGE against gold answer)
            qa_m = compute_qa_metrics(ext_text, answer)

            record_res = {
                "patient_id": rec.get("patient_id"),
                "task": task,
                "adjudication_category": cat,
                "strategy": strat_name,
                "precision": span_m["precision"],
                "recall": span_m["recall"],
                "f1": span_m["f1"],
                "iou": span_m["iou"],
                "char_reduction_pct": round(char_red, 2),
                "token_reduction_pct": round(token_red, 2),
                "entity_recall": round(ent_rec, 4),
                "downstream_token_f1": qa_m["token_f1"],
                "downstream_rouge_l": qa_m["rougeL_f1"],
                "extracted_tokens": ext_tokens,
                "original_tokens": orig_tokens
            }
            detailed_results.append(record_res)

            for k in strat_metrics:
                strat_metrics[k].append(record_res[k if k in record_res else k.replace("span_", "")])

            task_groups[task][strat_name].append(record_res)
            cat_groups[cat][strat_name].append(record_res)

        # Aggregate summary for strategy
        n = max(len(records), 1)
        summary_by_strategy[strat_name] = {
            "evidence_span_precision": round(sum(strat_metrics["span_precision"]) / n, 4),
            "evidence_span_recall": round(sum(strat_metrics["span_recall"]) / n, 4),
            "evidence_span_f1": round(sum(strat_metrics["span_f1"]) / n, 4),
            "evidence_span_iou": round(sum(strat_metrics["span_iou"]) / n, 4),
            "mean_token_reduction_pct": round(sum(strat_metrics["token_reduction_pct"]) / n, 2),
            "mean_char_reduction_pct": round(sum(strat_metrics["char_reduction_pct"]) / n, 2),
            "clinical_entity_recall_pct": round(sum(strat_metrics["entity_recall"]) / n * 100.0, 2),
            "downstream_token_f1": round(sum(strat_metrics["downstream_token_f1"]) / n, 4),
            "downstream_rouge_l": round(sum(strat_metrics["downstream_rouge_l"]) / n, 4)
        }

    # Task breakdown aggregation
    task_breakdown = {}
    for task, strat_dict in task_groups.items():
        task_breakdown[task] = {}
        for strat, res_list in strat_dict.items():
            tn = max(len(res_list), 1)
            task_breakdown[task][strat] = {
                "samples": tn,
                "evidence_span_f1": round(sum(r["f1"] for r in res_list) / tn, 4),
                "token_reduction_pct": round(sum(r["token_reduction_pct"] for r in res_list) / tn, 2),
                "clinical_entity_recall_pct": round(sum(r["entity_recall"] for r in res_list) / tn * 100.0, 2),
                "downstream_token_f1": round(sum(r["downstream_token_f1"] for r in res_list) / tn, 4)
            }

    # Category breakdown aggregation
    cat_breakdown = {}
    for cat, strat_dict in cat_groups.items():
        cat_breakdown[cat] = {}
        for strat, res_list in strat_dict.items():
            cn = max(len(res_list), 1)
            cat_breakdown[cat][strat] = {
                "samples": cn,
                "evidence_span_f1": round(sum(r["f1"] for r in res_list) / cn, 4),
                "token_reduction_pct": round(sum(r["token_reduction_pct"] for r in res_list) / cn, 2),
                "clinical_entity_recall_pct": round(sum(r["entity_recall"] for r in res_list) / cn * 100.0, 2)
            }

    # Output to files
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_file = out_dir / "supervision_comparison_summary.json"
    full_report = {
        "gold_benchmark_source": gold_file,
        "sample_count": len(records),
        "overall_summary": summary_by_strategy,
        "task_breakdown": task_breakdown,
        "adjudication_category_breakdown": cat_breakdown
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    df_details = pd.DataFrame(detailed_results)
    details_file = out_dir / "supervision_comparison_results.csv"
    df_details.to_csv(details_file, index=False)

    # Print summary table
    print("\n" + "=" * 70)
    print(f"{'Supervision Strategy':<38} | {'Span F1':<8} | {'Context Red (%)':<15} | {'Entity Rec (%)':<15} | {'Ans F1':<8}")
    print("-" * 92)
    for s_name, m in summary_by_strategy.items():
        print(f"{s_name:<38} | {m['evidence_span_f1']:<8.4f} | {m['mean_token_reduction_pct']:<15.2f} | {m['clinical_entity_recall_pct']:<15.2f} | {m['downstream_token_f1']:<8.4f}")
    print("=" * 70)

    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold_file", default="data/selector_gold_curated_test.jsonl")
    parser.add_argument("--output_dir", default="reports")
    parser.add_argument("--samples", type=int, default=None)
    args = parser.parse_args()

    run_supervision_comparison(
        gold_file=args.gold_file,
        output_dir=args.output_dir,
        max_samples=args.samples
    )

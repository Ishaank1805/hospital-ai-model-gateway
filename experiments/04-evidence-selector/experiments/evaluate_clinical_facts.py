"""
Clinical Fact Preservation Benchmark.
Evaluates medical entity retention, dosage preservation, negation consistency,
and factual safety across all 4 experimental conditions (400 evaluations).
"""

import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator.clinical_fact_evaluator import ClinicalFactEvaluator

def run_evaluation(csv_file: str, data_file: str, sample_llm_evals: int = 25):
    print("=" * 70)
    print("CLINICAL FACT PRESERVATION & SAFETY BENCHMARK")
    print(f"Results File: {csv_file}")
    print(f"Reference File: {data_file}")
    print(f"LLM Clinical Safety Sample Count per Condition: {sample_llm_evals}")
    print("=" * 70)

    # Load Reference Records
    references = {}
    with open(data_file, "r") as f:
        for line in f:
            rec = json.loads(line)
            references[rec["patient_id"]] = rec.get("reference_answer", "")

    # Load Results CSV
    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} evaluations across {df['condition'].nunique()} conditions.")

    evaluator = ClinicalFactEvaluator()
    results = []

    # Map to track how many LLM evaluations run per condition
    llm_counts = {cond: 0 for cond in df["condition"].unique()}

    for idx, row in df.iterrows():
        p_id = row["patient_id"]
        cond = row["condition"]
        gen_summary = str(row.get("generated_summary", ""))
        ref_answer = references.get(p_id, "")

        use_llm = (llm_counts[cond] < sample_llm_evals)
        eval_metrics = evaluator.evaluate_sample(
            reference=ref_answer,
            generated=gen_summary,
            use_llm=use_llm
        )
        if use_llm and eval_metrics.get("llm_eval_status") == "SUCCESS":
            llm_counts[cond] += 1

        results.append({
            "patient_id": p_id,
            "condition": cond,
            "dosage_recall": eval_metrics["dosage_recall"],
            "ref_dosages_count": eval_metrics["ref_dosages_count"],
            "hallucinated_dosages_count": eval_metrics["hallucinated_dosages_count"],
            "negation_conflicts": eval_metrics["negation_conflicts"],
            "negation_conflicting_terms": ";".join(eval_metrics.get("negation_conflicting_terms", [])),
            "llm_factual_score": eval_metrics.get("llm_factual_score"),
            "critical_errors": eval_metrics.get("critical_errors"),
            "llm_eval_status": eval_metrics.get("llm_eval_status"),
            "rougeL": row.get("rougeL", 0.0),
            "privacy_leaked": row.get("privacy_leaked", 0)
        })

    res_df = pd.DataFrame(results)

    # Save detailed CSV
    out_csv = Path("reports/clinical_fact_preservation_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    # Compute Summary Aggregations
    summary = res_df.groupby("condition").agg(
        total_evaluations=("patient_id", "count"),
        mean_dosage_recall=("dosage_recall", "mean"),
        avg_hallucinated_dosages=("hallucinated_dosages_count", "mean"),
        total_negation_conflicts=("negation_conflicts", "sum"),
        llm_evaluated_samples=("llm_factual_score", lambda x: int(x.dropna().count())),
        mean_factual_score=("llm_factual_score", lambda x: round(x.dropna().mean(), 2) if not x.dropna().empty else None),
        mean_critical_errors=("critical_errors", lambda x: round(x.dropna().mean(), 2) if not x.dropna().empty else None),
        mean_rougeL=("rougeL", "mean")
    ).reset_index()

    out_json = Path("reports/clinical_fact_preservation_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary.to_dict(orient="records"), f, indent=2)

    print("\n" + "=" * 70)
    print("CLINICAL FACT PRESERVATION SUMMARY RESULTS")
    print("=" * 70)
    print(summary.to_string(index=False))
    print(f"\nDetailed CSV: {out_csv}")
    print(f"Summary JSON: {out_json}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_file", type=str, default="reports/neural_4gpu_Qwen_Qwen2.5-3B-Instruct_llm_injected_results.csv")
    parser.add_argument("--data_file", type=str, default="data/summarization_pilot_llm_injected.jsonl")
    parser.add_argument("--sample_llm", type=int, default=10)
    args = parser.parse_args()

    run_evaluation(args.csv_file, args.data_file, sample_llm_evals=args.sample_llm)

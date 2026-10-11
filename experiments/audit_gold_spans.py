"""
Audit and Verification Harness for Gold-Evidence Spans.
Performs stratified auditing of automatically aligned gold spans across clinical tasks
to measure:
  1. Distinctive Clinical Entity Coverage (% of non-generic answer facts present in gold span)
  2. Question Directive Relevance (% of selected sentences addressing question intent)
  3. Sentence Economy & Spurious Sentence Rate (% of selected sentences lacking unique facts)
  4. Clinical Fact Support Categorization (Full Support / Partial Support / Unsupported)
"""

import re
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple

# Broad clinical and grammatical stopwords that should NOT count as distinctive evidence
CLINICAL_STOPWORDS = {
    "the", "and", "was", "for", "with", "that", "this", "from", "were", "have", "been",
    "has", "had", "are", "not", "but", "also", "well", "both", "each", "some", "such",
    "patient", "given", "noted", "reported", "history", "hospital", "admitted", "discharge",
    "discharged", "treatment", "treated", "presents", "presented", "examination", "findings",
    "diagnosed", "diagnosis", "results", "resulted", "there", "their", "these", "those",
    "which", "about", "after", "before", "during", "while", "daily", "twice", "three",
    "first", "second", "found", "using", "shows", "showed", "underwent", "performed",
    "indicated", "summary", "admission", "note", "clinical", "year", "years", "old",
    "male", "female", "man", "woman", "date", "status", "post", "prior", "plan"
}

def extract_distinctive_entities(text: str) -> Set[str]:
    """
    Extracts informative clinical tokens: alphanumeric words >= 3 chars,
    excluding common clinical stopwords.
    """
    words = re.findall(r"\b[a-zA-Z0-9\-\.\%]{3,}\b", text.lower())
    return {w for w in words if w not in CLINICAL_STOPWORDS and not re.match(r"^\d+$", w) or re.search(r"\d+(?:mg|g|mcg|ml|mmhg|\%|cm)", w)}

def audit_record(record: Dict[str, Any]) -> Dict[str, Any]:
    note = record["note"]
    question = record["question"]
    answer = record["answer"]
    gold_spans = record["gold_spans"]
    task = record.get("task", "Question Answering")
    patient_id = record["patient_id"]

    # Extract text of gold spans
    selected_texts = [note[s:e].strip() for s, e in gold_spans if s < e]
    combined_gold_text = " ".join(selected_texts)

    # 1. Distinctive Answer Entity Coverage
    distinctive_ans_entities = extract_distinctive_entities(answer)
    span_entities = extract_distinctive_entities(combined_gold_text)

    if distinctive_ans_entities:
        covered_entities = distinctive_ans_entities & span_entities
        entity_coverage = len(covered_entities) / len(distinctive_ans_entities)
    else:
        # If answer had only generic words, check exact substring match
        covered_entities = set()
        entity_coverage = 1.0 if answer.strip().lower() in combined_gold_text.lower() else 0.0

    # 2. Sentence-Level Economy (detect spurious sentences)
    useful_sentences = 0
    spurious_sentences = 0
    for s_text in selected_texts:
        s_ents = extract_distinctive_entities(s_text)
        if s_ents & distinctive_ans_entities:
            useful_sentences += 1
        else:
            spurious_sentences += 1

    total_sentences = max(len(selected_texts), 1)
    spurious_rate = spurious_sentences / total_sentences
    sentence_precision = useful_sentences / total_sentences

    # 3. Question Directive Relevance
    q_tokens = extract_distinctive_entities(question)
    q_relevance = 1.0 if (q_tokens & span_entities) or len(q_tokens) == 0 else 0.0

    # 4. Support Categorization
    if entity_coverage >= 0.85:
        support_category = "Full Support"
    elif entity_coverage >= 0.50:
        support_category = "Partial Support"
    else:
        support_category = "Unsupported"

    return {
        "patient_id": patient_id,
        "task": task,
        "question": question,
        "answer": answer,
        "num_gold_spans": len(gold_spans),
        "total_gold_chars": len(combined_gold_text),
        "distinctive_entities_count": len(distinctive_ans_entities),
        "covered_entities_count": len(covered_entities),
        "distinctive_entity_coverage": round(entity_coverage, 4),
        "sentence_precision": round(sentence_precision, 4),
        "spurious_sentence_rate": round(spurious_rate, 4),
        "question_relevance": q_relevance,
        "support_category": support_category
    }

def run_gold_span_audit(
    dataset_file: str = "data/selector_test.jsonl",
    sample_size: int = 100,
    output_dir: str = "reports"
):
    print("=" * 70)
    print("GOLD EVIDENCE SPAN GROUNDING & FIDELITY AUDIT")
    print(f"Target Dataset: {dataset_file}")
    print(f"Audit Sample:   {sample_size} records")
    print("=" * 70)

    records = []
    with open(dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))

    print(f"Loaded {len(records)} candidate records.")
    
    # Stratify by task
    from collections import defaultdict
    task_groups = defaultdict(list)
    for r in records:
        task_groups[r.get("task", "QA")].append(r)

    sampled_records = []
    per_task_target = max(1, sample_size // len(task_groups))
    for t_name, recs in task_groups.items():
        sampled_records.extend(recs[:per_task_target])
    sampled_records = sampled_records[:sample_size]

    print(f"Auditing {len(sampled_records)} stratified records across {len(task_groups)} tasks...")

    audit_results = [audit_record(r) for r in sampled_records]
    df = pd.DataFrame(audit_results)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / "gold_span_audit_results.csv", index=False)

    # Summary Statistics
    total_audited = len(df)
    full_support_pct = (df["support_category"] == "Full Support").mean() * 100.0
    partial_support_pct = (df["support_category"] == "Partial Support").mean() * 100.0
    unsupported_pct = (df["support_category"] == "Unsupported").mean() * 100.0
    mean_entity_coverage = df["distinctive_entity_coverage"].mean() * 100.0
    mean_sentence_precision = df["sentence_precision"].mean() * 100.0
    mean_spurious_rate = df["spurious_sentence_rate"].mean() * 100.0

    # Per-task breakdown
    task_summary = []
    for t_name, group in df.groupby("task"):
        task_summary.append({
            "Task": t_name,
            "Samples": len(group),
            "Full Support (%)": round((group["support_category"] == "Full Support").mean() * 100.0, 1),
            "Partial Support (%)": round((group["support_category"] == "Partial Support").mean() * 100.0, 1),
            "Unsupported (%)": round((group["support_category"] == "Unsupported").mean() * 100.0, 1),
            "Distinctive Entity Coverage (%)": round(group["distinctive_entity_coverage"].mean() * 100.0, 1),
            "Sentence Precision (%)": round(group["sentence_precision"].mean() * 100.0, 1)
        })

    summary = {
        "total_audited": total_audited,
        "full_support_rate_pct": round(full_support_pct, 2),
        "partial_support_rate_pct": round(partial_support_pct, 2),
        "unsupported_rate_pct": round(unsupported_pct, 2),
        "mean_distinctive_entity_coverage_pct": round(mean_entity_coverage, 2),
        "mean_sentence_precision_pct": round(mean_sentence_precision, 2),
        "mean_spurious_sentence_rate_pct": round(mean_spurious_rate, 2),
        "per_task_breakdown": task_summary
    }

    with open(out_path / "gold_span_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("GOLD SPAN AUDIT RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total Audited Samples:              {total_audited}")
    print(f"Full Support Rate:                  {full_support_pct:.1f}%")
    print(f"Partial Support Rate:               {partial_support_pct:.1f}%")
    print(f"Unsupported / Spurious Rate:        {unsupported_pct:.1f}%")
    print(f"Mean Distinctive Entity Coverage:   {mean_entity_coverage:.1f}%")
    print(f"Mean Sentence Precision:            {mean_sentence_precision:.1f}%")
    print(f"Mean Spurious Sentence Rate:        {mean_spurious_rate:.1f}%")
    print("=" * 70)
    print("\nPer-Task Breakdown:")
    print(pd.DataFrame(task_summary).to_string(index=False))
    print("=" * 70)
    print(f"Saved artifacts to {output_dir}/gold_span_audit_results.csv and .json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="data/selector_test.jsonl")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--out_dir", type=str, default="reports")
    args = parser.parse_args()

    run_gold_span_audit(
        dataset_file=args.dataset,
        sample_size=args.samples,
        output_dir=args.out_dir
    )

"""
Asclepius Span Alignment Feasibility Audit.
Audits the feasibility of deriving high-confidence gold evidence spans
from question-answer pairs across all 8 Asclepius clinical tasks.
"""

import re
import json
import argparse
from pathlib import Path
from collections import defaultdict
import pandas as pd
from datasets import load_dataset

DATASET_ID = "starmpcc/Asclepius-Synthetic-Clinical-Notes"

def split_sentences(text: str):
    """Splits clinical note into individual sentences while preserving positions."""
    # Split by period followed by space or newline, or double newlines
    sentence_spans = []
    matches = list(re.finditer(r"(?:[^\n.!?]+[\.!?]+|\n+)", text))
    for m in matches:
        s = m.group().strip()
        if len(s) > 3:
            sentence_spans.append((m.start(), m.end(), s))
    if not sentence_spans and text.strip():
        sentence_spans.append((0, len(text), text.strip()))
    return sentence_spans

def clean_tokens(text: str):
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))

def evaluate_alignment(note: str, question: str, answer: str, task: str):
    """
    Evaluates evidence span alignment for a single record.
    """
    ans_clean = answer.strip()
    note_lower = note.lower()
    ans_lower = ans_clean.lower()

    # 1. Exact Verbatim Substring Alignment
    exact_match = ans_lower in note_lower if len(ans_lower) > 3 else False
    exact_span = None
    if exact_match:
        start_idx = note_lower.find(ans_lower)
        end_idx = start_idx + len(ans_lower)
        exact_span = (start_idx, end_idx, note[start_idx:end_idx])

    # 2. Sentence-Level Evidence Alignment
    sentences = split_sentences(note)
    ans_tokens = clean_tokens(answer)
    q_tokens = clean_tokens(question)

    best_sent = None
    max_token_overlap = 0.0
    best_sent_idx = -1

    for idx, (s_start, s_end, s_text) in enumerate(sentences):
        sent_tokens = clean_tokens(s_text)
        if not sent_tokens:
            continue
        # Overlap with answer
        overlap_ans = len(ans_tokens & sent_tokens) / max(len(ans_tokens), 1)
        # Combined relevance
        score = overlap_ans
        if score > max_token_overlap:
            max_token_overlap = score
            best_sent = (s_start, s_end, s_text)
            best_sent_idx = idx

    high_confidence_sentence = (max_token_overlap >= 0.7) or exact_match
    moderate_confidence_sentence = (max_token_overlap >= 0.4)

    # Calculate evidence compression ratio
    evidence_char_len = len(best_sent[2]) if best_sent else (len(exact_span[2]) if exact_span else 0)
    note_len = max(len(note), 1)
    evidence_ratio = round(evidence_char_len / note_len, 4)

    return {
        "exact_match": exact_match,
        "max_token_overlap": round(max_token_overlap, 3),
        "high_confidence": high_confidence_sentence,
        "moderate_confidence": moderate_confidence_sentence,
        "evidence_char_len": evidence_char_len,
        "note_char_len": note_len,
        "evidence_ratio": evidence_ratio,
        "total_sentences": len(sentences),
        "matched_sentence_idx": best_sent_idx
    }

def run_audit(samples_per_task: int = 150):
    print("=" * 70)
    print("ASCLEPIUS SPAN ALIGNMENT FEASIBILITY AUDIT")
    print(f"Target Samples per Task: {samples_per_task}")
    print("=" * 70)

    print("Streaming Asclepius dataset from HuggingFace...")
    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    task_records = defaultdict(list)
    counts = defaultdict(int)
    total_needed = samples_per_task * 8

    for record in ds:
        t = record["task"]
        if counts[t] < samples_per_task:
            task_records[t].append(record)
            counts[t] += 1
            if sum(counts.values()) % 100 == 0:
                print(f"Collected {sum(counts.values())}/{total_needed} records...")
        all_tasks = [
            "Question Answering", "Abbreviation Expansion", "Relation Extraction",
            "Named Entity Recognition", "Summarization", "Temporal Information Extraction",
            "Coreference Resolution", "Paraphrasing"
        ]
        if all(counts[t] >= samples_per_task for t in all_tasks):
            break

    print(f"\nCompleted collection of {sum(counts.values())} records across 8 tasks.")

    task_results = []
    all_evals = []

    for task_name, records in task_records.items():
        n = len(records)
        exact_count = 0
        high_conf_count = 0
        mod_conf_count = 0
        avg_overlap = 0.0
        avg_ratio = 0.0

        for r in records:
            res = evaluate_alignment(
                note=r["note"],
                question=r["question"],
                answer=r["answer"],
                task=task_name
            )
            exact_count += int(res["exact_match"])
            high_conf_count += int(res["high_confidence"])
            mod_conf_count += int(res["moderate_confidence"])
            avg_overlap += res["max_token_overlap"]
            avg_ratio += res["evidence_ratio"]

            all_evals.append({
                "patient_id": r["patient_id"],
                "task": task_name,
                "exact_match": res["exact_match"],
                "max_token_overlap": res["max_token_overlap"],
                "high_confidence": res["high_confidence"],
                "evidence_ratio": res["evidence_ratio"]
            })

        task_results.append({
            "task": task_name,
            "sample_size": n,
            "exact_verbatim_pct": round((exact_count / n) * 100, 1),
            "high_confidence_span_pct": round((high_conf_count / n) * 100, 1),
            "moderate_confidence_span_pct": round((mod_conf_count / n) * 100, 1),
            "mean_token_overlap": round(avg_overlap / n, 3),
            "mean_evidence_compression_ratio": round(avg_ratio / n, 3)
        })

    summary_df = pd.DataFrame(task_results).sort_values("high_confidence_span_pct", ascending=False)
    
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    summary_df.to_csv(out_dir / "span_alignment_by_task.csv", index=False)
    
    with open(out_dir / "span_alignment_audit.json", "w") as f:
        json.dump(summary_df.to_dict(orient="records"), f, indent=2)

    print("\n" + "=" * 70)
    print("SPAN ALIGNMENT FEASIBILITY SUMMARY BY TASK")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print(f"\nSaved CSV: {out_dir / 'span_alignment_by_task.csv'}")
    print(f"Saved JSON: {out_dir / 'span_alignment_audit.json'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_per_task", type=int, default=100)
    args = parser.parse_args()

    run_audit(samples_per_task=args.samples_per_task)

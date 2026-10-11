"""
Dataset Generator for Task-Conditioned Clinical Text Selector.
Extracts high-confidence evidence spans from Asclepius across extractive tasks
and outputs split datasets (train/val/test) partitioned by patient_id.
"""

import re
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset

DATASET_ID = "starmpcc/Asclepius-Synthetic-Clinical-Notes"
ELIGIBLE_TASKS = {
    "Question Answering",
    "Temporal Information Extraction",
    "Relation Extraction"
}

def split_sentences_with_offsets(text: str):
    """
    Splits text into sentences, returning (start_char, end_char, sentence_text).
    """
    sentence_spans = []
    # Match sentences ending with period, exclamation, question mark, or double newline
    matches = list(re.finditer(r"(?:[^\n.!?]+[\.!?]+|\n+)", text))
    for m in matches:
        s = m.group()
        s_stripped = s.strip()
        if len(s_stripped) > 5:
            # Adjust offset to stripped content
            start = m.start() + (len(s) - len(s.lstrip()))
            end = start + len(s_stripped)
            sentence_spans.append((start, end, s_stripped))
    if not sentence_spans and text.strip():
        s_stripped = text.strip()
        start = len(text) - len(text.lstrip())
        sentence_spans.append((start, start + len(s_stripped), s_stripped))
    return sentence_spans

def clean_tokens(text: str):
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))

def extract_gold_spans(note: str, question: str, answer: str, min_recall: float = 0.80):
    """
    Greedy multi-sentence evidence alignment.
    Returns (gold_spans, final_recall, coverage_ratio) or None if below min_recall.
    """
    sentences = split_sentences_with_offsets(note)
    ans_tokens = clean_tokens(answer)
    if not ans_tokens or not sentences:
        return None

    selected_spans = []
    selected_indices = set()
    covered_tokens = set()

    # Greedily select top supporting sentences up to 5 sentences
    for _ in range(min(5, len(sentences))):
        best_new_tokens = 0
        best_idx = -1
        for idx, (s_start, s_end, s_text) in enumerate(sentences):
            if idx in selected_indices:
                continue
            s_toks = clean_tokens(s_text)
            new_toks = len((s_toks & ans_tokens) - covered_tokens)
            if new_toks > best_new_tokens:
                best_new_tokens = new_toks
                best_idx = idx

        if best_idx != -1 and best_new_tokens > 0:
            selected_indices.add(best_idx)
            s_start, s_end, s_text = sentences[best_idx]
            selected_spans.append((s_start, s_end))
            s_toks = clean_tokens(s_text)
            covered_tokens.update(s_toks & ans_tokens)

            recall = len(covered_tokens) / len(ans_tokens)
            if recall >= min_recall:
                break
        else:
            break

    final_recall = len(covered_tokens) / len(ans_tokens)
    if final_recall < min_recall:
        return None

    # Sort spans in original source order
    selected_spans.sort(key=lambda x: x[0])

    # Merge overlapping or contiguous spans
    merged_spans = []
    for span in selected_spans:
        if not merged_spans:
            merged_spans.append(span)
        else:
            prev_start, prev_end = merged_spans[-1]
            cur_start, cur_end = span
            if cur_start <= prev_end + 2:
                merged_spans[-1] = (prev_start, max(prev_end, cur_end))
            else:
                merged_spans.append(span)

    evidence_chars = sum(end - start for start, end in merged_spans)
    coverage_ratio = evidence_chars / max(len(note), 1)

    return {
        "gold_spans": merged_spans,
        "evidence_recall": round(final_recall, 4),
        "coverage_ratio": round(coverage_ratio, 4),
        "sentences_selected": len(selected_spans)
    }

def generate_dataset(
    target_train: int = 5000,
    target_val: int = 500,
    target_test: int = 500,
    output_dir: str = "data"
):
    print("=" * 70)
    print("TASK-CONDITIONED SELECTOR DATASET GENERATOR")
    print(f"Target: Train={target_train}, Val={target_val}, Test={target_test}")
    print("=" * 70)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("Loading Asclepius dataset in streaming mode...")
    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    total_target = target_train + target_val + target_test
    aligned_records = []
    scanned = 0

    for r in ds:
        scanned += 1
        t = r.get("task", "")
        if t not in ELIGIBLE_TASKS:
            continue

        p_id = r["patient_id"]
        note = r["note"]
        q = r["question"]
        ans = r["answer"]

        # Only process notes of reasonable length (>100 chars and <4000 chars)
        if len(note) < 100 or len(note) > 4000:
            continue

        alignment = extract_gold_spans(note, q, ans, min_recall=0.80)
        if alignment is not None:
            aligned_records.append({
                "patient_id": p_id,
                "task": t,
                "question": q,
                "answer": ans,
                "note": note,
                "gold_spans": alignment["gold_spans"],
                "evidence_recall": alignment["evidence_recall"],
                "coverage_ratio": alignment["coverage_ratio"],
                "sentences_selected": alignment["sentences_selected"]
            })

            if len(aligned_records) % 250 == 0:
                print(f"Aligned {len(aligned_records)}/{total_target} records (Scanned {scanned} notes)...")

            if len(aligned_records) >= total_target:
                break

    print(f"\nSuccessfully aligned {len(aligned_records)} high-confidence records from {scanned} candidates.")

    # Partition by patient_id to prevent data leakage across splits
    random.seed(42)
    patient_map = defaultdict(list)
    for r in aligned_records:
        patient_map[r["patient_id"]].append(r)

    unique_patients = list(patient_map.keys())
    random.shuffle(unique_patients)

    val_count = 0
    test_count = 0
    train_count = 0

    val_records = []
    test_records = []
    train_records = []

    for p in unique_patients:
        p_recs = patient_map[p]
        if val_count < target_val:
            val_records.extend(p_recs)
            val_count += len(p_recs)
        elif test_count < target_test:
            test_records.extend(p_recs)
            test_count += len(p_recs)
        else:
            train_records.extend(p_recs)
            train_count += len(p_recs)
            if train_count >= target_train:
                break

    # Save splits
    splits = [
        ("selector_train.jsonl", train_records),
        ("selector_val.jsonl", val_records),
        ("selector_test.jsonl", test_records)
    ]

    for fname, data in splits:
        fpath = out_path / fname
        with open(fpath, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"Saved {fname}: {len(data)} examples ({len(set(r['patient_id'] for r in data))} unique patients)")

    # Compute Summary Stats
    summary = {
        "total_aligned": len(aligned_records),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "test_samples": len(test_records),
        "avg_coverage_ratio": round(sum(r["coverage_ratio"] for r in aligned_records) / len(aligned_records), 4),
        "avg_evidence_recall": round(sum(r["evidence_recall"] for r in aligned_records) / len(aligned_records), 4),
    }

    with open(out_path / "selector_dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDataset generation completed successfully!")
    print(f"Average evidence context size: {summary['avg_coverage_ratio']*100:.1f}% (compression: {(1-summary['avg_coverage_ratio'])*100:.1f}%)")
    print(f"Average evidence recall: {summary['avg_evidence_recall']*100:.1f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--val", type=int, default=300)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()

    generate_dataset(
        target_train=args.train,
        target_val=args.val,
        target_test=args.test,
        output_dir=args.out_dir
    )

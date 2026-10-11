"""
Task-Conditioned Clinical Text Selector Evaluation Benchmark.
Evaluates span precision, span recall, span F1, and context compression
comparing:
  1. Full Note Baseline
  2. Rule-Based Section Minimizer
  3. Lexical Keyword Selector
  4. Trained Task-Conditioned PubMedBERT Selector
"""

import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Set

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.minimizer.section_extractor import extract_clinical_sections
from src.selector.model import TaskConditionedTextSelector

def compute_span_overlap(pred_spans: List[Tuple[int, int]], gold_spans: List[Tuple[int, int]], text_len: int):
    """
    Computes character-level precision, recall, and F1 between predicted and gold spans.
    """
    pred_chars = set()
    for start, end in pred_spans:
        pred_chars.update(range(max(0, start), min(text_len, end)))

    gold_chars = set()
    for start, end in gold_spans:
        gold_chars.update(range(max(0, start), min(text_len, end)))

    if not gold_chars:
        return 1.0, 1.0, 1.0

    tp = len(pred_chars & gold_chars)
    fp = len(pred_chars - gold_chars)
    fn = len(gold_chars - pred_chars)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)

    return round(prec, 4), round(rec, 4), round(f1, 4)

def lexical_keyword_select(note: str, question: str, max_sentences: int = 3) -> Tuple[str, List[Tuple[int, int]]]:
    """
    Baseline: selects sentences with highest unigram overlap with the question.
    """
    import re
    sentences = []
    for m in re.finditer(r"(?:[^\n.!?]+[\.!?]+|\n+)", note):
        s = m.group().strip()
        if len(s) > 5:
            start = m.start() + (len(m.group()) - len(m.group().lstrip()))
            sentences.append((start, start + len(s), s))

    q_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", question.lower()))
    scored = []
    for s_start, s_end, s_text in sentences:
        s_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", s_text.lower()))
        overlap = len(q_words & s_words)
        scored.append((overlap, s_start, s_end, s_text))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:max_sentences]
    top.sort(key=lambda x: x[1])  # Preserve source order

    spans = [(s[1], s[2]) for s in top]
    text = "\n".join(s[3] for s in top) if top else note
    return text, spans

def run_evaluation(
    test_file: str = "data/selector_test.jsonl",
    checkpoint_dir: str = "checkpoints/task_selector",
    output_dir: str = "reports"
):
    print("=" * 70)
    print("TASK-CONDITIONED CLINICAL SELECTOR EVALUATION BENCHMARK")
    print(f"Test Dataset:   {test_file}")
    print(f"Checkpoint Dir: {checkpoint_dir}")
    print("=" * 70)

    # Load test records
    test_records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_records.append(json.loads(line.strip()))

    print(f"Loaded {len(test_records)} test examples.")

    # Load trained selector
    print("Loading trained PubMedBERT selector...")
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    try:
        selector = TaskConditionedTextSelector(model_name=checkpoint_dir, device=device)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load local checkpoint ({e}). Using base encoder for evaluation.")
        selector = TaskConditionedTextSelector(device=device)

    results = []

    for idx, rec in enumerate(test_records):
        note = rec["note"]
        q = rec["question"]
        task = rec.get("task", "Question Answering")
        gold_spans = rec["gold_spans"]
        orig_len = len(note)

        # 1. Full Note Baseline (Keep 100%)
        p_full, r_full, f1_full = compute_span_overlap([(0, orig_len)], gold_spans, orig_len)
        results.append({
            "patient_id": rec["patient_id"],
            "method": "1_Full_Note",
            "context_chars": orig_len,
            "reduction_pct": 0.0,
            "precision": p_full,
            "recall": r_full,
            "f1": f1_full
        })

        # 2. Rule-Based Section Minimizer
        sec_text, sec_meta = extract_clinical_sections(note)
        # Approximate section spans
        sec_len = len(sec_text)
        sec_reduct = max(0.0, (orig_len - sec_len) / max(1, orig_len)) * 100.0
        # Exact true section spans preserved from original text
        sec_spans = sec_meta.get("section_spans", [])
        p_sec, r_sec, f1_sec = compute_span_overlap(sec_spans, gold_spans, orig_len)
        results.append({
            "patient_id": rec["patient_id"],
            "method": "2_Section_Minimizer",
            "context_chars": sec_len,
            "reduction_pct": round(sec_reduct, 2),
            "precision": p_sec,
            "recall": r_sec,
            "f1": f1_sec
        })

        # 3. Lexical Keyword Selector Baseline
        lex_text, lex_spans = lexical_keyword_select(note, q, max_sentences=3)
        lex_len = len(lex_text)
        lex_reduct = max(0.0, (orig_len - lex_len) / max(1, orig_len)) * 100.0
        p_lex, r_lex, f1_lex = compute_span_overlap(lex_spans, gold_spans, orig_len)
        results.append({
            "patient_id": rec["patient_id"],
            "method": "3_Lexical_Keyword_Selector",
            "context_chars": lex_len,
            "reduction_pct": round(lex_reduct, 2),
            "precision": p_lex,
            "recall": r_lex,
            "f1": f1_lex
        })

        # 4. Learned Task-Conditioned Selector (PubMedBERT)
        sel_out = selector.select_evidence(note, q, task=task, threshold=0.5)
        pred_spans = sel_out["selected_spans"]
        p_nn, r_nn, f1_nn = compute_span_overlap(pred_spans, gold_spans, orig_len)
        results.append({
            "patient_id": rec["patient_id"],
            "method": "4_Learned_Task_Selector",
            "context_chars": sel_out["selected_char_count"],
            "reduction_pct": sel_out["char_reduction_pct"],
            "precision": p_nn,
            "recall": r_nn,
            "f1": f1_nn
        })

    df = pd.DataFrame(results)

    # Output reports
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "selector_evaluation_results.csv", index=False)

    summary = df.groupby("method").agg(
        avg_context_chars=("context_chars", "mean"),
        avg_reduction_pct=("reduction_pct", "mean"),
        span_precision=("precision", "mean"),
        span_recall=("recall", "mean"),
        span_f1=("f1", "mean")
    ).reset_index()

    with open(out_dir / "selector_evaluation_summary.json", "w") as f:
        json.dump(summary.to_dict(orient="records"), f, indent=2)

    print("\n" + "=" * 70)
    print("COMPARATIVE EVALUATION RESULTS (Across Selection Methods)")
    print("=" * 70)
    print(summary.to_string(index=False))
    print(f"\nSaved detailed CSV: {out_dir / 'selector_evaluation_results.csv'}")
    print(f"Saved summary JSON: {out_dir / 'selector_evaluation_summary.json'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="data/selector_test.jsonl")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/task_selector")
    parser.add_argument("--out_dir", type=str, default="reports")
    args = parser.parse_args()

    run_evaluation(
        test_file=args.test_file,
        checkpoint_dir=args.checkpoint,
        output_dir=args.out_dir
    )

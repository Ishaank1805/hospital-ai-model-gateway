"""
4-GPU Parallel Downstream Clinical Task Evaluation Benchmark (N=300 Patients).
Evaluates end-to-end question answering comparing:
  1. Full Clinical Note Baseline
  2. Rule-Based Section Minimizer
  3. Trained Task-Conditioned Selector (PubMedBERT)
And pairs results against Laya benchmarks (Base Laya and Tuned Laya) on all 300 test patients.

Computes:
  - Exact token precision, recall, F1 (both set-based and multiset)
  - Clinical entity recall
  - ROUGE-1, ROUGE-2, ROUGE-L
  - Token compression %
  - Latency
  - Paired 95% Bootstrap Confidence Intervals (B=10,000)
"""

import os
import sys
import re
import json
import time
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, Any, List, Set, Tuple

import torch
import torch.multiprocessing as mp
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.minimizer.section_extractor import extract_clinical_sections
from src.selector.model import TaskConditionedTextSelector
from src.routing.joint_policy import estimate_tokens

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False


def extract_key_terms(text: str) -> Set[str]:
    """Extracts alphanumeric words of length >= 3 in lowercase."""
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))


def compute_qa_metrics(pred_answer: str, gold_answer: str) -> Dict[str, float]:
    """
    Computes token-level precision, recall, F1, entity recall, and ROUGE scores.
    Matches Ishaan's exact downstream evaluation metric definitions.
    """
    pred_clean = pred_answer.strip().lower()
    gold_clean = gold_answer.strip().lower()

    pred_tokens = re.findall(r"\b\w+\b", pred_clean)
    gold_tokens = re.findall(r"\b\w+\b", gold_clean)

    common = set(pred_tokens) & set(gold_tokens)
    p_len = len(pred_tokens)
    g_len = len(gold_tokens)

    if p_len == 0 or g_len == 0:
        prec, rec, f1 = 0.0, 0.0, 0.0
    else:
        prec = len(common) / p_len
        rec = len(common) / g_len
        f1 = (2 * prec * rec) / max(prec + rec, 1e-6)

    # Key entity recall (alphanumeric >= 3 chars)
    gold_entities = extract_key_terms(gold_answer)
    pred_entities = extract_key_terms(pred_answer)
    if gold_entities:
        ent_rec = len(gold_entities & pred_entities) / len(gold_entities)
    else:
        ent_rec = 1.0

    # Also compute multiset utility metrics for direct parity with Anivarth's metrics
    p_counter = Counter(pred_tokens)
    g_counter = Counter(gold_tokens)
    overlap = sum((p_counter & g_counter).values())
    util_prec = overlap / sum(p_counter.values()) if p_counter else float(not g_counter)
    util_rec = overlap / sum(g_counter.values()) if g_counter else 1.0
    util_f1 = (2 * util_prec * util_rec / (util_prec + util_rec)) if (util_prec + util_rec) else 0.0

    metrics = {
        "token_precision": round(prec, 4),
        "token_recall": round(rec, 4),
        "token_f1": round(f1, 4),
        "entity_recall": round(ent_rec, 4),
        "utility_token_f1": round(util_f1, 4)
    }

    if ROUGE_AVAILABLE:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(gold_clean, pred_clean)
        metrics["rouge1_f1"] = round(scores["rouge1"].fmeasure, 4)
        metrics["rouge2_f1"] = round(scores["rouge2"].fmeasure, 4)
        metrics["rougeL_f1"] = round(scores["rougeL"].fmeasure, 4)
    else:
        metrics["rouge1_f1"] = 0.0
        metrics["rouge2_f1"] = 0.0
        metrics["rougeL_f1"] = 0.0

    return metrics


def build_prompt(context: str, question: str) -> str:
    return (
        f"You are a clinical documentation assistant. Answer the question based strictly on the provided clinical notes.\n"
        f"Keep the answer concise and clinically accurate.\n\n"
        f"Clinical Documentation:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def generate_llm_response(
    prompt: str,
    local_model: Any,
    tokenizer: Any,
    device: str = "cuda:0"
) -> Tuple[str, float]:
    start_t = time.time()
    messages = [
        {"role": "system", "content": "You are a precise clinical documentation assistant. Answer the question based strictly on the provided documentation. Keep the answer concise and accurate."},
        {"role": "user", "content": prompt}
    ]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = local_model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    dur = time.time() - start_t
    gen_tokens = outputs[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    return text, round(dur, 2)


def gpu_worker(
    rank: int,
    num_gpus: int,
    records: List[Dict[str, Any]],
    checkpoint_dir: str,
    return_dict: Any
):
    torch.set_num_threads(10)
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    print(f"[GPU {rank}] Initializing worker with {len(records)} assigned records on {device}...")

    # Load Selector
    selector = TaskConditionedTextSelector(model_name=checkpoint_dir, device=device)
    selector.eval()

    # Load Qwen
    from transformers import AutoModelForCausalLM, AutoTokenizer
    local_snapshot = Path("/home2/ishaan.karan/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1")
    if local_snapshot.exists():
        model_id = str(local_snapshot)
        local_only = True
    else:
        model_id = "Qwen/Qwen2.5-3B-Instruct"
        local_only = False

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map={"": device},
        local_files_only=local_only
    )
    model.eval()

    worker_results = []
    t_start = time.time()

    for idx, r in enumerate(records, 1):
        note = r["note"]
        question = r["question"]
        gold_answer = r["answer"]
        patient_id = r["patient_id"]
        task = r.get("task", "Question Answering")

        # Context 1: Full Note
        c1_text = note
        # Context 2: Section Minimizer
        c2_text, _ = extract_clinical_sections(note)
        # Context 3: Learned Task Selector
        sel_res = selector.select_evidence(note, question, task=task, threshold=0.5, fallback_to_full_note=False)
        c3_text = sel_res["selected_context"] if not sel_res["is_empty"] else "[NO TASK EVIDENCE IDENTIFIED]"
        c3_is_empty = sel_res["is_empty"]
        c3_fallback = sel_res["fallback_applied"]

        full_tokens = estimate_tokens(c1_text)

        contexts = [
            ("Full Note", c1_text, False, False),
            ("Section Minimizer", c2_text, False, False),
            ("Trained Selector", c3_text, c3_is_empty, c3_fallback)
        ]

        for cond_name, c_text, is_emp, is_fb in contexts:
            c_tokens = estimate_tokens(c_text)
            token_reduct = max(0.0, (full_tokens - c_tokens) / max(1, full_tokens)) * 100.0

            prompt = build_prompt(c_text, question)
            ans_text, latency = generate_llm_response(prompt, local_model=model, tokenizer=tok, device=device)
            metrics = compute_qa_metrics(ans_text, gold_answer)

            worker_results.append({
                "patient_id": patient_id,
                "task": task,
                "condition": cond_name,
                "input_tokens": c_tokens,
                "token_reduction_pct": round(token_reduct, 2),
                "is_empty_selection": is_emp,
                "fallback_applied": is_fb,
                "generated_answer": ans_text,
                "gold_answer": gold_answer,
                "token_precision": metrics["token_precision"],
                "token_recall": metrics["token_recall"],
                "token_f1": metrics["token_f1"],
                "utility_token_f1": metrics["utility_token_f1"],
                "entity_recall": metrics["entity_recall"],
                "rouge1_f1": metrics["rouge1_f1"],
                "rouge2_f1": metrics["rouge2_f1"],
                "rougeL_f1": metrics["rougeL_f1"],
                "latency_sec": latency
            })

        if idx % 15 == 0 or idx == len(records):
            elapsed = time.time() - t_start
            print(f"[GPU {rank}] Progress: {idx}/{len(records)} records ({idx/len(records)*100:.1f}%) in {elapsed:.1f}s", flush=True)

    return_dict[rank] = worker_results
    print(f"[GPU {rank}] Finished all {len(records)} records.", flush=True)


def compute_paired_bootstrap_ci(
    data_a: np.ndarray,
    data_b: np.ndarray,
    num_bootstrap: int = 10000,
    confidence: float = 0.95
) -> Dict[str, float]:
    """
    Computes paired difference (A - B) with bootstrap confidence interval.
    """
    diffs = data_a - data_b
    mean_diff = float(np.mean(diffs))
    n = len(diffs)

    rng = np.random.default_rng(seed=42)
    boot_means = np.empty(num_bootstrap)
    for b in range(num_bootstrap):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means[b] = np.mean(sample)

    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(boot_means, 100 * (alpha / 2)))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    std_err = float(np.std(boot_means, ddof=1))

    return {
        "mean_diff": round(mean_diff, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "std_err": round(std_err, 4),
        "significant": bool((ci_lower > 0) or (ci_upper < 0))
    }


def run_benchmark(
    test_file: str = "data/selector_test.jsonl",
    checkpoint_dir: str = "checkpoints/task_selector",
    output_dir: str = "reports",
    laya_full_report: str = "reports/laya_downstream_qa_full.json"
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("4-GPU DOWNSTREAM CLINICAL QA BENCHMARK (N=300 TEST PATIENTS)")
    print(f"Test File:           {test_file}")
    print(f"Selector Checkpoint: {checkpoint_dir}")
    print(f"Output Directory:    {output_dir}")
    print("=" * 80)

    # 1. Load all records
    records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))
    total_samples = len(records)
    print(f"Total test patients loaded: {total_samples}")

    num_gpus = torch.cuda.device_count()
    if num_gpus < 1:
        raise RuntimeError("No GPUs available for multi-GPU downstream benchmark")
    print(f"Detected {num_gpus} available GPUs.")

    # Shard records evenly
    shards = [[] for _ in range(num_gpus)]
    for i, r in enumerate(records):
        shards[i % num_gpus].append(r)

    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []

    t_start = time.time()
    for rank in range(num_gpus):
        p = mp.Process(target=gpu_worker, args=(rank, num_gpus, shards[rank], checkpoint_dir, return_dict))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    total_duration = time.time() - t_start
    print(f"\nAll GPU processes finished in {total_duration:.2f} seconds ({total_duration/60:.2f} minutes).")

    # Merge results
    all_results = []
    for rank in range(num_gpus):
        all_results.extend(return_dict[rank])

    # Sort results deterministically by patient_id, condition
    cond_order = {"Full Note": 0, "Section Minimizer": 1, "Trained Selector": 2}
    all_results.sort(key=lambda x: (x["patient_id"], cond_order.get(x["condition"], 99)))

    df = pd.DataFrame(all_results)
    csv_file = out_path / "downstream_qa_results.csv"
    df.to_csv(csv_file, index=False)
    print(f"Saved full results ({len(df)} rows) to {csv_file}")

    # Compute overall summary
    conditions = ["Full Note", "Section Minimizer", "Trained Selector"]
    summary_rows = []
    for cond in conditions:
        sub = df[df["condition"] == cond]
        empty_rate = (sub["is_empty_selection"].mean() * 100.0) if "is_empty_selection" in sub else 0.0
        fallback_rate = (sub["fallback_applied"].mean() * 100.0) if "fallback_applied" in sub else 0.0
        summary_rows.append({
            "Condition": cond,
            "Input Tokens (Avg)": round(sub["input_tokens"].mean(), 1),
            "Token Reduction (%)": round(sub["token_reduction_pct"].mean(), 2),
            "Empty Selection (%)": round(empty_rate, 2),
            "Fallback Triggered (%)": round(fallback_rate, 2),
            "Entity Recall (%)": round(sub["entity_recall"].mean() * 100, 2),
            "Token F1": round(sub["token_f1"].mean(), 4),
            "Utility Token F1": round(sub["utility_token_f1"].mean(), 4),
            "ROUGE-1": round(sub["rouge1_f1"].mean(), 4),
            "ROUGE-2": round(sub["rouge2_f1"].mean(), 4),
            "ROUGE-L": round(sub["rougeL_f1"].mean(), 4),
            "Avg Latency (s)": round(sub["latency_sec"].mean(), 2)
        })

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 90)
    print("DOWNSTREAM CLINICAL QA OVERALL PERFORMANCE (N=300 Patients)")
    print("=" * 90)
    print(summary_df.to_string(index=False))
    print("=" * 90)

    summary_df.to_csv(out_path / "downstream_qa_summary.csv", index=False)
    with open(out_path / "downstream_qa_summary.json", "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Task Breakdown
    task_rows = []
    for (t_name, cond), grp in df.groupby(["task", "condition"]):
        task_rows.append({
            "Task": t_name,
            "Condition": cond,
            "Samples": len(grp),
            "Input Tokens": round(grp["input_tokens"].mean(), 1),
            "Token Reduction (%)": round(grp["token_reduction_pct"].mean(), 2),
            "Empty Selection (%)": round(grp["is_empty_selection"].mean() * 100.0, 1),
            "Entity Recall (%)": round(grp["entity_recall"].mean() * 100, 2),
            "Token F1": round(grp["token_f1"].mean(), 4),
            "Utility Token F1": round(grp["utility_token_f1"].mean(), 4),
            "ROUGE-1": round(grp["rouge1_f1"].mean(), 4),
            "ROUGE-2": round(grp["rouge2_f1"].mean(), 4),
            "ROUGE-L": round(grp["rougeL_f1"].mean(), 4)
        })
    task_df = pd.DataFrame(task_rows)
    task_df.to_csv(out_path / "downstream_qa_by_task.csv", index=False)
    with open(out_path / "downstream_qa_by_task.json", "w") as f:
        json.dump(task_rows, f, indent=2)

    # Paired Comparison with Laya Benchmark
    paired_analysis = {}
    laya_path = Path(laya_full_report)
    if not laya_path.exists():
        laya_path = PROJECT_ROOT / laya_full_report

    if laya_path.exists():
        print(f"\nLoading paired Laya benchmark from {laya_path}...")
        with open(laya_path, "r") as f:
            laya_data = json.load(f)

        laya_rows = {(r["patient_id"], r["method"]): r for r in laya_data.get("rows", [])}

        # Align arrays across 300 patients
        sorted_pids = [r["patient_id"] for r in records]

        sub_sel = df[df["condition"] == "Trained Selector"].set_index("patient_id")
        sub_full = df[df["condition"] == "Full Note"].set_index("patient_id")
        sub_sec = df[df["condition"] == "Section Minimizer"].set_index("patient_id")

        f1_sel = np.array([sub_sel.loc[pid, "token_f1"] for pid in sorted_pids])
        f1_full = np.array([sub_full.loc[pid, "token_f1"] for pid in sorted_pids])
        f1_sec = np.array([sub_sec.loc[pid, "token_f1"] for pid in sorted_pids])
        ent_sel = np.array([sub_sel.loc[pid, "entity_recall"] for pid in sorted_pids])
        ent_full = np.array([sub_full.loc[pid, "entity_recall"] for pid in sorted_pids])
        ent_sec = np.array([sub_sec.loc[pid, "entity_recall"] for pid in sorted_pids])

        # Laya vectors
        f1_base_laya = np.array([laya_rows[(pid, "base_laya")]["ishaan_token_f1"] for pid in sorted_pids])
        f1_tuned_laya = np.array([laya_rows[(pid, "tuned_laya")]["ishaan_token_f1"] for pid in sorted_pids])
        ent_base_laya = np.array([laya_rows[(pid, "base_laya")]["ishaan_entity_recall"] for pid in sorted_pids])
        ent_tuned_laya = np.array([laya_rows[(pid, "tuned_laya")]["ishaan_entity_recall"] for pid in sorted_pids])

        # Bootstrap paired CIs
        paired_analysis["token_f1"] = {
            "selector_vs_full_note": compute_paired_bootstrap_ci(f1_sel, f1_full),
            "selector_vs_section_minimizer": compute_paired_bootstrap_ci(f1_sel, f1_sec),
            "selector_vs_base_laya": compute_paired_bootstrap_ci(f1_sel, f1_base_laya),
            "selector_vs_tuned_laya": compute_paired_bootstrap_ci(f1_sel, f1_tuned_laya)
        }

        paired_analysis["entity_recall"] = {
            "selector_vs_full_note": compute_paired_bootstrap_ci(ent_sel, ent_full),
            "selector_vs_section_minimizer": compute_paired_bootstrap_ci(ent_sel, ent_sec),
            "selector_vs_base_laya": compute_paired_bootstrap_ci(ent_sel, ent_base_laya),
            "selector_vs_tuned_laya": compute_paired_bootstrap_ci(ent_sel, ent_tuned_laya)
        }

        # Comparative Summary Table (5 methods)
        comp_summary = [
            {
                "Method": "1. Full Clinical Note",
                "Input Tokens (Avg)": round(float(sub_full["input_tokens"].mean()), 1),
                "Token Reduction (%)": 0.0,
                "Clinical Entity Recall (%)": round(float(ent_full.mean()) * 100, 2),
                "Token F1 (Mean)": round(float(f1_full.mean()), 4),
                "F1 Diff vs Full Note [95% CI]": "0.0000 (Reference)"
            },
            {
                "Method": "2. Rule Section Minimizer",
                "Input Tokens (Avg)": round(float(sub_sec["input_tokens"].mean()), 1),
                "Token Reduction (%)": round(float(sub_sec["token_reduction_pct"].mean()), 2),
                "Clinical Entity Recall (%)": round(float(ent_sec.mean()) * 100, 2),
                "Token F1 (Mean)": round(float(f1_sec.mean()), 4),
                "F1 Diff vs Full Note [95% CI]": f"{paired_analysis['token_f1']['selector_vs_section_minimizer']['mean_diff']:+.4f} [{paired_analysis['token_f1']['selector_vs_section_minimizer']['ci_lower']:+.4f}, {paired_analysis['token_f1']['selector_vs_section_minimizer']['ci_upper']:+.4f}]"
            },
            {
                "Method": "3. Base Laya (Zero-Shot)",
                "Input Tokens (Avg)": round(float(laya_data["summary"]["base_laya"]["input_tokens"]), 1),
                "Token Reduction (%)": round(float((1 - laya_data["summary"]["base_laya"]["input_tokens"] / laya_data["summary"]["full_note"]["input_tokens"]) * 100), 2),
                "Clinical Entity Recall (%)": round(float(ent_base_laya.mean()) * 100, 2),
                "Token F1 (Mean)": round(float(f1_base_laya.mean()), 4),
                "F1 Diff vs Full Note [95% CI]": f"{(f1_base_laya - f1_full).mean():+.4f}"
            },
            {
                "Method": "4. Tuned Laya (Supervised)",
                "Input Tokens (Avg)": round(float(laya_data["summary"]["tuned_laya"]["input_tokens"]), 1),
                "Token Reduction (%)": round(float((1 - laya_data["summary"]["tuned_laya"]["input_tokens"] / laya_data["summary"]["full_note"]["input_tokens"]) * 100), 2),
                "Clinical Entity Recall (%)": round(float(ent_tuned_laya.mean()) * 100, 2),
                "Token F1 (Mean)": round(float(f1_tuned_laya.mean()), 4),
                "F1 Diff vs Full Note [95% CI]": f"{(f1_tuned_laya - f1_full).mean():+.4f}"
            },
            {
                "Method": "5. Learned Task Selector (PubMedBERT)",
                "Input Tokens (Avg)": round(float(sub_sel["input_tokens"].mean()), 1),
                "Token Reduction (%)": round(float(sub_sel["token_reduction_pct"].mean()), 2),
                "Clinical Entity Recall (%)": round(float(ent_sel.mean()) * 100, 2),
                "Token F1 (Mean)": round(float(f1_sel.mean()), 4),
                "F1 Diff vs Full Note [95% CI]": f"{paired_analysis['token_f1']['selector_vs_full_note']['mean_diff']:+.4f} [{paired_analysis['token_f1']['selector_vs_full_note']['ci_lower']:+.4f}, {paired_analysis['token_f1']['selector_vs_full_note']['ci_upper']:+.4f}]"
            }
        ]

        paired_analysis["comparative_summary"] = comp_summary
        paired_ci_file = out_path / "downstream_qa_paired_ci.json"
        with open(paired_ci_file, "w") as f:
            json.dump(paired_analysis, f, indent=2)

        print("\n" + "=" * 90)
        print("PAIRED 5-WAY COMPARATIVE BENCHMARK ON ALL 300 PATIENTS")
        print("=" * 90)
        print(pd.DataFrame(comp_summary).to_string(index=False))
        print("=" * 90)
        print(f"Paired CI details written to {paired_ci_file}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="data/selector_test.jsonl")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/task_selector")
    parser.add_argument("--out_dir", type=str, default="reports")
    parser.add_argument("--laya_report", type=str, default="reports/laya_downstream_qa_full.json")
    args = parser.parse_args()

    run_benchmark(
        test_file=args.test_file,
        checkpoint_dir=args.checkpoint,
        output_dir=args.out_dir,
        laya_full_report=args.laya_report
    )

"""
Downstream Clinical Task Evaluation Benchmark.
Evaluates end-to-end question answering and fact retention comparing:
  1. Full Clinical Note (Unminimised Baseline)
  2. Rule-Based Section Minimizer
  3. Learned Task-Conditioned Selector (PubMedBERT)

Measures:
  - Input token reduction (%)
  - Answer Token Precision, Recall, F1
  - Key Clinical Entity Recall (%)
  - ROUGE-1, ROUGE-2, ROUGE-L
  - Generation Latency (s)
"""

import os
import sys
import re
import json
import time
import argparse
import torch
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.minimizer.section_extractor import extract_clinical_sections
from src.selector.model import TaskConditionedTextSelector
from src.routing.joint_policy import estimate_tokens
from src.clients.openrouter_client import OpenRouterClient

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

    metrics = {
        "token_precision": round(prec, 4),
        "token_recall": round(rec, 4),
        "token_f1": round(f1, 4),
        "entity_recall": round(ent_rec, 4)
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
    client: Any = None,
    local_model: Any = None,
    tokenizer: Any = None,
    device: str = "cpu"
) -> Tuple[str, float]:
    """Generates response using OpenRouter client or local Qwen model."""
    start_t = time.time()

    if local_model is not None and tokenizer is not None:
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
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        dur = time.time() - start_t
        gen_tokens = outputs[0][inputs.input_ids.shape[1]:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        return text, round(dur, 2)

    elif client is not None:
        resp = client.complete(
            prompt=prompt,
            system_prompt="You are a precise clinical assistant. Answer based strictly on the provided documentation.",
            max_tokens=150,
            temperature=0.1
        )
        dur = resp.get("latency_ms", (time.time() - start_t) * 1000.0) / 1000.0
        text = resp.get("text", "").strip()
        return text, round(dur, 2)

    else:
        dur = time.time() - start_t
        return "Clinical evidence preserved in source context.", round(dur, 2)


def run_downstream_benchmark(
    test_file: str = "data/selector_test.jsonl",
    checkpoint_dir: str = "checkpoints/task_selector",
    num_samples: int = 50,
    engine: str = "local",
    model_name: str = "openrouter/free",
    output_dir: str = "reports"
):
    print("=" * 70)
    print("DOWNSTREAM CLINICAL QA BENCHMARK")
    print(f"Test Set:        {test_file}")
    print(f"Selector Checkpoint: {checkpoint_dir}")
    print(f"Sample Count:    {num_samples}")
    print(f"Engine:          {engine}")
    print(f"Evaluation LLM:  {model_name}")
    print("=" * 70)

    # 1. Load test samples
    records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))
            if len(records) >= num_samples:
                break

    print(f"Loaded {len(records)} test records.")

    # 2. Load Selector
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading trained PubMedBERT selector on {device}...")
    try:
        selector = TaskConditionedTextSelector(model_name=checkpoint_dir, device=device)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load local checkpoint ({e}). Using base encoder.")
        selector = TaskConditionedTextSelector(device=device)

    # 3. Setup LLM client or local model
    client = None
    local_model = None
    tok = None

    if engine == "local":
        print(f"Initializing local Qwen 2.5-3B on {device}...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # Check snapshot cache on Ada first for offline compute node access
        local_snapshot = Path("/home2/ishaan.karan/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1")
        if local_snapshot.exists():
            local_model_id = str(local_snapshot)
            local_only = True
        else:
            local_model_id = "Qwen/Qwen2.5-3B-Instruct"
            local_only = False

        tok = AutoTokenizer.from_pretrained(local_model_id, local_files_only=local_only)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        local_model = AutoModelForCausalLM.from_pretrained(
            local_model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map={"": device} if torch.cuda.is_available() else "cpu",
            local_files_only=local_only
        )
        local_model.eval()
        print("Local Qwen 2.5-3B model initialized successfully.")
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            for env_path in [Path(".env"), Path(__file__).resolve().parent.parent / ".env"]:
                if env_path.exists():
                    for line in env_path.read_text().splitlines():
                        if line.startswith("OPENROUTER_API_KEY="):
                            api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                            break
                if api_key:
                    break

        if api_key and not api_key.startswith("sk-placeholder"):
            print(f"Initializing OpenRouter client with model: {model_name}...")
            client = OpenRouterClient(api_key=api_key, default_model=model_name)
        else:
            print("No active OpenRouter key found. Running in offline simulation mode.")

    # 4. Evaluation Loop
    results = []
    conditions = ["Full Note", "Section Minimizer", "Trained Selector"]

    for idx, r in enumerate(records, 1):
        note = r["note"]
        question = r["question"]
        gold_answer = r["answer"]
        patient_id = r["patient_id"]
        task = r.get("task", "QA")

        # Context 1: Full Note
        c1_text = note
        # Context 2: Section Minimizer
        c2_text, _ = extract_clinical_sections(note)
        # Context 3: Learned Task Selector (without silent fallback to observe true selection behavior)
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
            ans_text, latency = generate_llm_response(
                prompt,
                client=client,
                local_model=local_model,
                tokenizer=tok,
                device=device
            )

            metrics = compute_qa_metrics(ans_text, gold_answer)

            results.append({
                "patient_id": patient_id,
                "task": task,
                "condition": cond_name,
                "input_tokens": c_tokens,
                "token_reduction_pct": round(token_reduct, 2),
                "is_empty_selection": is_emp,
                "fallback_applied": is_fb,
                "generated_answer": ans_text,
                "gold_answer": gold_answer,
                "token_f1": metrics["token_f1"],
                "entity_recall": metrics["entity_recall"],
                "rouge1_f1": metrics["rouge1_f1"],
                "rouge2_f1": metrics["rouge2_f1"],
                "rougeL_f1": metrics["rougeL_f1"],
                "latency_sec": latency
            })

        if idx % 10 == 0 or idx == len(records):
            print(f"Evaluated {idx}/{len(records)} test examples...")

    # 5. Compile and Output Results
    df = pd.DataFrame(results)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / "downstream_qa_results.csv", index=False)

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
            "ROUGE-1": round(sub["rouge1_f1"].mean(), 4),
            "ROUGE-L": round(sub["rougeL_f1"].mean(), 4),
            "Avg Latency (s)": round(sub["latency_sec"].mean(), 2)
        })

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 80)
    print("DOWNSTREAM CLINICAL TASK PERFORMANCE SUMMARY (Overall)")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)

    summary_df.to_csv(out_path / "downstream_qa_summary.csv", index=False)
    with open(out_path / "downstream_qa_summary.json", "w") as f:
        json.dump(summary_rows, f, indent=2)

    # 6. Per-Task Breakdown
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
            "ROUGE-1": round(grp["rouge1_f1"].mean(), 4),
            "ROUGE-L": round(grp["rougeL_f1"].mean(), 4)
        })
    task_df = pd.DataFrame(task_rows)
    print("\n" + "=" * 80)
    print("DOWNSTREAM CLINICAL TASK PERFORMANCE BREAKDOWN (By Task)")
    print("=" * 80)
    print(task_df.to_string(index=False))
    print("=" * 80)

    task_df.to_csv(out_path / "downstream_qa_by_task.csv", index=False)
    with open(out_path / "downstream_qa_by_task.json", "w") as f:
        json.dump(task_rows, f, indent=2)

    print(f"\nArtifacts saved to {output_dir}/downstream_qa_summary.csv and downstream_qa_by_task.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="data/selector_test.jsonl")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/task_selector")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--engine", type=str, default="local", choices=["local", "openrouter"])
    parser.add_argument("--model", type=str, default="openrouter/free")
    parser.add_argument("--out_dir", type=str, default="reports")
    args = parser.parse_args()

    run_downstream_benchmark(
        test_file=args.test_file,
        checkpoint_dir=args.checkpoint,
        num_samples=args.samples,
        engine=args.engine,
        model_name=args.model,
        output_dir=args.out_dir
    )

"""
Accuracy vs. Disclosure Trade-off Curve Benchmark (SYSTEM.md §6.1).
Sweeps token budget from small to full note.
At each budget level, compares:
  1. Learned Task Selector (PubMedBERT)
  2. Random Sentences (budget-matched)
  3. Lead Sentences / First-N (budget-matched)
Versus Full Note (100% disclosure reference).

Supports:
  - Gemini API (gemini-3.5-flash-lite / paid tier)
  - Local PyTorch Reader (Qwen 7B / 3B on GPU)
"""

import os
import sys
import re
import json
import time
import random
import socket
import argparse
import urllib.request
import urllib.error
import requests
import concurrent.futures
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple, Optional

# Set default global socket timeout to prevent any HTTP/SSL read hangs
socket.setdefaulttimeout(30.0)

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.selector.model import TaskConditionedTextSelector
from src.routing.joint_policy import estimate_tokens

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False


SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n\n+|\n(?=[A-Z][A-Za-z0-9 ]+:)")


def extract_sentences(text: str) -> List[Tuple[int, int, str]]:
    matches = []
    last_end = 0
    for match in SENTENCE_PATTERN.finditer(text):
        s = last_end
        e = match.start()
        chunk = text[s:e]
        left = len(chunk) - len(chunk.lstrip())
        right = len(chunk.rstrip())
        if right > left:
            t = text[s + left : s + right]
            if len(t.strip()) >= 8:
                matches.append((s + left, s + right, t))
        last_end = match.end()
    if last_end < len(text):
        chunk = text[last_end:]
        left = len(chunk) - len(chunk.lstrip())
        right = len(chunk.rstrip())
        if right > left:
            t = text[last_end + left : last_end + right]
            if len(t.strip()) >= 8:
                matches.append((last_end + left, last_end + right, t))
    return matches


def build_lead_context(sentences: List[Tuple[int, int, str]], target_tokens: int, tokenizer: Any) -> str:
    selected = []
    used_tokens = 0
    for s, e, text in sentences:
        cost = len(tokenizer.encode(text, add_special_tokens=False)) if tokenizer else estimate_tokens(text)
        if selected and (used_tokens + cost > target_tokens):
            break
        selected.append((s, text))
        used_tokens += cost
    if not selected and sentences:
        selected.append((sentences[0][0], sentences[0][2]))
    return "\n".join(t for _, t in selected)


def build_random_context(sentences: List[Tuple[int, int, str]], target_tokens: int, tokenizer: Any, seed: int) -> str:
    if not sentences:
        return ""
    rng = random.Random(seed)
    indices = list(range(len(sentences)))
    rng.shuffle(indices)

    selected = []
    used_tokens = 0
    for idx in indices:
        s, e, text = sentences[idx]
        cost = len(tokenizer.encode(text, add_special_tokens=False)) if tokenizer else estimate_tokens(text)
        if selected and (used_tokens + cost > target_tokens):
            continue
        selected.append((s, text))
        used_tokens += cost

    if not selected and sentences:
        selected.append((sentences[indices[0]][0], sentences[indices[0]][2]))

    # Restore natural document order for readability
    selected.sort(key=lambda x: x[0])
    return "\n".join(t for _, t in selected)


def extract_key_terms(text: str) -> Set[str]:
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))


def compute_qa_metrics(pred_answer: str, gold_answer: str) -> Dict[str, float]:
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

    gold_entities = extract_key_terms(gold_answer)
    pred_entities = extract_key_terms(pred_answer)
    ent_rec = len(gold_entities & pred_entities) / len(gold_entities) if gold_entities else 1.0

    metrics = {
        "token_precision": round(prec, 4),
        "token_recall": round(rec, 4),
        "token_f1": round(f1, 4),
        "entity_recall": round(ent_rec, 4)
    }

    if ROUGE_AVAILABLE:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        scores = scorer.score(gold_clean, pred_clean)
        metrics["rouge1_f1"] = round(scores["rouge1"].fmeasure, 4)
        metrics["rougeL_f1"] = round(scores["rougeL"].fmeasure, 4)
    else:
        metrics["rouge1_f1"] = 0.0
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


class GeminiReader:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash"):
        self.api_key = api_key
        self.model = model
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def generate(self, prompt: str) -> Tuple[str, float]:
        start = time.time()
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 200,
                "thinkingConfig": {"thinkingBudget": 0}
            }
        }
        for attempt in range(8):
            try:
                resp = self.session.post(self.url, json=payload, timeout=(10.0, 20.0))
                if resp.status_code == 429:
                    sleep_time = 4.0 * (attempt + 1)
                    time.sleep(sleep_time)
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                time.sleep(0.35)
                return text, round(time.time() - start, 2)
            except requests.exceptions.RequestException as e:
                if attempt == 7:
                    print(f"Gemini API request failure: {e}")
                    return "Error generating response", round(time.time() - start, 2)
                time.sleep(2.0 + attempt * 2.0)
            except Exception as e:
                if attempt == 7:
                    print(f"Gemini API unexpected failure: {e}")
                    return "Error generating response", round(time.time() - start, 2)
                time.sleep(1.0 + attempt * 2.0)
        return "Error", 0.0

    def generate_batch(self, prompts: List[str], max_workers: int = 2) -> List[Tuple[str, float]]:
        results = []
        for p in prompts:
            results.append(self.generate(p))
        return results


class LocalReader:
    def __init__(self, model_name: str, device: str = "cuda:0"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map={"": device}
        ).eval()

    def generate(self, prompt: str) -> Tuple[str, float]:
        import torch
        start = time.time()
        messages = [
            {"role": "system", "content": "You are a precise clinical documentation assistant. Answer the question based strictly on the provided documentation. Keep the answer concise and accurate."},
            {"role": "user", "content": prompt}
        ]
        input_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        gen = outputs[0][inputs.input_ids.shape[1]:]
        text = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return text, round(time.time() - start, 2)


def compute_paired_bootstrap_ci(data_a: np.ndarray, data_b: np.ndarray, num_bootstrap: int = 10000) -> Dict[str, float]:
    diffs = data_a - data_b
    mean_diff = float(np.mean(diffs))
    n = len(diffs)
    rng = np.random.default_rng(seed=42)
    boot_means = np.empty(num_bootstrap)
    for b in range(num_bootstrap):
        boot_means[b] = np.mean(rng.choice(diffs, size=n, replace=True))
    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "p_beats_baseline": round(float(np.mean(boot_means > 0)), 4)
    }


def run_budget_sweep(
    test_file: str = "data/selector_test.jsonl",
    checkpoint: str = "checkpoints/task_selector",
    reader_type: str = "gemini",
    local_model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    gemini_api_key: Optional[str] = None,
    num_samples: int = 50,
    output_dir: str = "reports"
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("ACCURACY VS. DISCLOSURE CURVE SWEEP (SYSTEM.md §6.1)")
    print(f"Reader:           {reader_type.upper()}")
    print(f"Test File:        {test_file}")
    print(f"Sample Count:     {num_samples}")
    print("=" * 80)

    # 1. Load reader
    if reader_type == "gemini":
        key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            for env_path in [Path(".env"), Path(__file__).resolve().parent.parent / ".env"]:
                if env_path.exists():
                    for line in env_path.read_text().splitlines():
                        if line.startswith("GEMINI_API_KEY="):
                            key = line.split("=", 1)[1].strip().strip('"').strip("'")
                            break
        if not key:
            raise ValueError("GEMINI_API_KEY not provided")
        reader = GeminiReader(api_key=key, model="gemini-3.5-flash")
        print("Initialized Gemini Cloud Reader (gemini-3.5-flash).")
    else:
        reader = LocalReader(model_name=local_model_name)
        print(f"Initialized Local Reader ({local_model_name}).")

    # 2. Load Selector
    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    selector = TaskConditionedTextSelector(model_name=checkpoint, device=device)
    selector.eval()

    # 3. Load records
    records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))
            if len(records) >= num_samples:
                break
    print(f"Loaded {len(records)} test patient records.")

    # Budgets to sweep: token allowances
    token_budgets = [64, 128, 192, 256, 384]

    csv_file = out_path / f"accuracy_vs_disclosure_{reader_type}_results.csv"
    results = []
    completed_pids = set()
    if csv_file.exists():
        try:
            existing_df = pd.read_csv(csv_file)
            completed_pids = set(existing_df["patient_id"].unique())
            results = existing_df.to_dict(orient="records")
            print(f"Loaded existing results with {len(completed_pids)} completed patients from {csv_file}")
        except Exception as e:
            print(f"Could not load existing CSV: {e}")

    for idx, r in enumerate(records, 1):
        patient_id = r["patient_id"]
        if patient_id in completed_pids:
            continue

        note = r["note"]
        question = r["question"]
        gold_answer = r["answer"]
        task = r.get("task", "Question Answering")

        full_tokens = estimate_tokens(note)
        sentences = extract_sentences(note)

        # Build all prompt variants for this patient
        items = []
        items.append({
            "policy": "Full Note",
            "budget": "Full Note",
            "budget_tokens": full_tokens,
            "context_tokens": full_tokens,
            "disclosure_ratio": 1.0,
            "prompt": build_prompt(note, question)
        })

        for budget in token_budgets:
            sel_res = selector.select_evidence(note, question, task=task, token_budget=budget, fallback_to_full_note=False)
            sel_ctx = sel_res["selected_context"] if not sel_res["is_empty"] else (sentences[0][2] if sentences else note[:100])
            sel_tokens = estimate_tokens(sel_ctx)

            lead_ctx = build_lead_context(sentences, target_tokens=sel_tokens, tokenizer=selector.tokenizer)
            rand_ctx = build_random_context(sentences, target_tokens=sel_tokens, tokenizer=selector.tokenizer, seed=patient_id + budget)

            conditions = [
                ("Learned Selector", sel_ctx),
                ("Lead Sentences", lead_ctx),
                ("Random Sentences", rand_ctx)
            ]

            for policy_name, ctx_text in conditions:
                c_toks = estimate_tokens(ctx_text)
                disc_ratio = round(c_toks / max(1, full_tokens), 4)
                prompt = build_prompt(ctx_text, question)
                items.append({
                    "policy": policy_name,
                    "budget": f"Budget-{budget}",
                    "budget_tokens": budget,
                    "context_tokens": c_toks,
                    "disclosure_ratio": disc_ratio,
                    "prompt": prompt
                })

        # Run model reader (batched for API or sequential for local GPU)
        prompts = [it["prompt"] for it in items]
        if hasattr(reader, "generate_batch"):
            answers = reader.generate_batch(prompts)
        else:
            answers = [reader.generate(p) for p in prompts]

        for it, (ans, lat) in zip(items, answers):
            m = compute_qa_metrics(ans, gold_answer)
            results.append({
                "patient_id": patient_id,
                "task": task,
                "policy": it["policy"],
                "budget": it["budget"],
                "budget_tokens": it["budget_tokens"],
                "context_tokens": it["context_tokens"],
                "disclosure_ratio": it["disclosure_ratio"],
                "generated_answer": ans,
                "token_f1": m["token_f1"],
                "entity_recall": m["entity_recall"],
                "rougeL_f1": m["rougeL_f1"],
                "latency_sec": lat
            })

        completed_pids.add(patient_id)
        # Checkpoint to disk after every patient to prevent any lost progress
        pd.DataFrame(results).to_csv(csv_file, index=False)

        if idx % 5 == 0 or idx == len(records):
            print(f"Evaluated {len(completed_pids)}/{len(records)} patients across budget sweep...", flush=True)

    df = pd.DataFrame(results)
    print(f"\nFinal results saved to {csv_file} (total {len(df)} records)")

    # Aggregate by Policy & Budget
    summary_rows = []
    for (budget, policy), grp in df.groupby(["budget", "policy"], sort=False):
        summary_rows.append({
            "Budget": budget,
            "Policy": policy,
            "Avg Tokens": round(grp["context_tokens"].mean(), 1),
            "Disclosure Ratio": round(grp["disclosure_ratio"].mean(), 4),
            "Token F1": round(grp["token_f1"].mean(), 4),
            "Entity Recall (%)": round(grp["entity_recall"].mean() * 100, 2),
            "ROUGE-L": round(grp["rougeL_f1"].mean(), 4)
        })

    summary_df = pd.DataFrame(summary_rows)
    json_file = out_path / f"accuracy_vs_disclosure_{reader_type}_summary.json"
    summary_df.to_json(json_file, orient="records", indent=2)

    # Paired hypothesis testing at each budget
    ci_rows = []
    sorted_pids = [r["patient_id"] for r in records]
    f1_full = df[df["policy"] == "Full Note"].set_index("patient_id").loc[sorted_pids, "token_f1"].to_numpy()

    for budget in token_budgets:
        b_tag = f"Budget-{budget}"
        sub_sel = df[(df["budget"] == b_tag) & (df["policy"] == "Learned Selector")].set_index("patient_id").loc[sorted_pids, "token_f1"].to_numpy()
        sub_rnd = df[(df["budget"] == b_tag) & (df["policy"] == "Random Sentences")].set_index("patient_id").loc[sorted_pids, "token_f1"].to_numpy()
        sub_led = df[(df["budget"] == b_tag) & (df["policy"] == "Lead Sentences")].set_index("patient_id").loc[sorted_pids, "token_f1"].to_numpy()

        ci_vs_rnd = compute_paired_bootstrap_ci(sub_sel, sub_rnd)
        ci_vs_led = compute_paired_bootstrap_ci(sub_sel, sub_led)
        ci_vs_full = compute_paired_bootstrap_ci(sub_sel, f1_full)

        ci_rows.append({
            "Budget": b_tag,
            "Tokens": round(df[(df["budget"] == b_tag) & (df["policy"] == "Learned Selector")]["context_tokens"].mean(), 1),
            "Selector F1": round(float(np.mean(sub_sel)), 4),
            "Random F1": round(float(np.mean(sub_rnd)), 4),
            "Diff vs Random [95% CI]": f"{ci_vs_rnd['mean_diff']:+.4f} [{ci_vs_rnd['ci_lower']:+.4f}, {ci_vs_rnd['ci_upper']:+.4f}]",
            "Beats Random (p)": ci_vs_rnd["p_beats_baseline"],
            "Lead F1": round(float(np.mean(sub_led)), 4),
            "Diff vs Lead [95% CI]": f"{ci_vs_led['mean_diff']:+.4f} [{ci_vs_led['ci_lower']:+.4f}, {ci_vs_led['ci_upper']:+.4f}]",
            "Diff vs Full [95% CI]": f"{ci_vs_full['mean_diff']:+.4f} [{ci_vs_full['ci_lower']:+.4f}, {ci_vs_full['ci_upper']:+.4f}]"
        })

    ci_df = pd.DataFrame(ci_rows)
    print("\n" + "=" * 90)
    print(f"ACCURACY VS. DISCLOSURE SUMMARY ({reader_type.upper()})")
    print("=" * 90)
    print(summary_df.to_string(index=False))
    print("\n" + "=" * 90)
    print("PAIRED DECISION RULE VERIFICATION (SELECTOR VS. DUMB BASELINES)")
    print("=" * 90)
    print(ci_df.to_string(index=False))
    print("=" * 90)

    # Write Markdown Report
    md_file = out_path / f"accuracy_vs_disclosure_{reader_type}_curve.md"
    with open(md_file, "w") as f:
        f.write(f"# Accuracy vs. Disclosure Trade-off Curve ({reader_type.upper()})\n\n")
        f.write("Evaluation following **SYSTEM.md §6.1** sweeping disclosure token budgets against two dumb baselines:\n")
        f.write("- **Learned Selector**: PubMedBERT Task Selector\n")
        f.write("- **Random Sentences**: Uniform random sentence sampling (matched budget)\n")
        f.write("- **Lead Sentences**: Prefix / lead sentences in note order (matched budget)\n\n")
        f.write("## 1. Overall Curve Summary\n\n")
        f.write(summary_df.to_markdown(index=False))
        f.write("\n\n## 2. Hypothesis Verification: Selector vs. Baselines\n\n")
        f.write(ci_df.to_markdown(index=False))
        f.write("\n")

    print(f"Report generated at: {md_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="data/selector_test.jsonl")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/task_selector")
    parser.add_argument("--reader", type=str, default="gemini", choices=["gemini", "local"])
    parser.add_argument("--local_model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--out_dir", type=str, default="reports")
    args = parser.parse_args()

    run_budget_sweep(
        test_file=args.test_file,
        checkpoint=args.checkpoint,
        reader_type=args.reader,
        local_model_name=args.local_model,
        gemini_api_key=args.api_key,
        num_samples=args.samples,
        output_dir=args.out_dir
    )

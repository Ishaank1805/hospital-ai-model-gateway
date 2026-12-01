"""Fixed local clinical QA comparisons; measured tokens are not monetary savings."""
import argparse
import hashlib
from collections import Counter
import math
from pathlib import Path
import re
import statistics
import time

from .benchmark_selection import stratified_limit
from .reporting import manifest, read_jsonl, write_report


def utility_metrics(answer, reference):
    predicted = Counter(re.findall(r"\w+", answer.lower()))
    gold = Counter(re.findall(r"\w+", reference.lower()))
    overlap = sum((predicted & gold).values())
    precision = overlap / sum(predicted.values()) if predicted else float(not gold)
    recall = overlap / sum(gold.values()) if gold else 1.0
    # Distinctive reference terms are a lexical proxy, not a clinical NER evaluator.
    distinctive = {word for word in gold if len(word) >= 5}
    return {"token_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "distinctive_term_recall": len(distinctive & predicted.keys()) / len(distinctive) if distinctive else 1.0}


def cost_estimate(input_tokens, output_tokens, input_usd_per_million, output_usd_per_million,
                  preprocessing_seconds, compute_usd_per_second):
    values = (input_tokens, output_tokens, input_usd_per_million, output_usd_per_million, preprocessing_seconds, compute_usd_per_second)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Costs, tokens, and durations must be finite and nonnegative")
    model = (input_tokens * input_usd_per_million + output_tokens * output_usd_per_million) / 1_000_000
    preprocessing = preprocessing_seconds * compute_usd_per_second
    return {"model_usd": model, "preprocessing_usd": preprocessing, "total_usd": model + preprocessing}


def section_context(note):
    from baselines.section_extractor import extract_clinical_sections
    return extract_clinical_sections(note)[0]


def consumed_token_usage(prompt_tokens, output_tokens, did_generate):
    return {"prompt_tokens": prompt_tokens, "input_tokens": prompt_tokens if did_generate else 0,
            "output_tokens": output_tokens if did_generate else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/selector_test.jsonl")
    parser.add_argument("--selection-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--privacy-first-laya-path")
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    parser.add_argument("--compute-usd-per-second", type=float)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.threads <= 0:
        parser.error("max-new-tokens and threads must be positive")
    if args.threads != 1:
        parser.error("CPU model runs are limited to one thread for this workstation")
    import json
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from rouge_score import rouge_scorer
    from .privacy import PresidioPrivacy
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from .thermal import ThermalGuard
    guard = ThermalGuard()
    guard.before_step()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.float32).eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    privacy = PresidioPrivacy(clinical=True)
    cached = json.loads(Path(args.selection_report).read_text())
    dataset_manifest = manifest(args.dataset, vars(args))
    dataset_manifest["selection_report"] = {"sha256": hashlib.sha256(Path(args.selection_report).read_bytes()).hexdigest(),
                                            "manifest": cached["manifest"]}
    if cached["manifest"]["dataset_sha256"] != dataset_manifest["dataset_sha256"]:
        parser.error("Selection report is from a different dataset")
    selections = {row["patient_id"]: row for row in cached["rows"] if row["method"] == "laya"}
    records = stratified_limit(read_jsonl(args.dataset), args.limit)
    if any(record["patient_id"] not in selections for record in records):
        parser.error("Missing cached Laya predictions for requested patients")
    methods = ["full_note", "section_minimizer", "laya", "laya_plus_privacy"]
    pipeline = None
    if args.privacy_first_laya_path:
        from .selection import LayaSelector
        from .pipeline import ClinicalPipeline
        selector = LayaSelector(lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
                                model_path=args.privacy_first_laya_path,
                                threshold=cached["manifest"]["settings"]["threshold"], thermal_guard=guard)
        pipeline = ClinicalPipeline(privacy, selector)
        methods.append("privacy_first_laya")
    rows = []
    configured_costs = all(value is not None for value in (args.input_usd_per_million, args.output_usd_per_million, args.compute_usd_per_second))
    dataset_manifest["comparison"] = "Fresh local same-model QA; smaller CPU pilot models are not reproductions of archived 3B results."
    for index, record in enumerate(records):
        for method in methods:
            begin = time.perf_counter()
            question = record["question"]
            if method == "full_note":
                context = record["note"]
                preprocessing_ms = 0
            elif method == "section_minimizer":
                context = section_context(record["note"])
                preprocessing_ms = (time.perf_counter() - begin) * 1000
            elif method == "privacy_first_laya":
                transformed = pipeline.process(record["note"], question, record["task"], cached["manifest"]["settings"]["token_budget"])
                context, question = transformed["context"], transformed["sanitized_question"]
                preprocessing_ms = transformed["preprocessing_ms"]
            else:
                selection = selections[record["patient_id"]]
                context = selection["selection"]["text"]
                preprocessing_ms = selection["latency_ms"]
                if method == "laya_plus_privacy":
                    context = privacy.redact(context).text
                    question = privacy.redact(question).text
                    preprocessing_ms += (time.perf_counter() - begin) * 1000
            messages = [{"role": "system", "content": "Answer the clinical question using only the provided note. Preserve negation, doses, and temporal facts. If evidence is insufficient, say insufficient evidence."},
                        {"role": "user", "content": f"Task: {record['task']}\nClinical note:\n{context}\nQuestion: {question}"}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt")
            start = time.perf_counter()
            with torch.inference_mode():
                if context:
                    output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                                            stopping_criteria=guard.generation_criteria())
                    new_tokens = output[0, inputs["input_ids"].shape[1]:]
                    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
                    output_tokens = len(new_tokens)
                else:
                    answer, output_tokens = "Insufficient evidence.", 0
            generation_ms = (time.perf_counter() - start) * 1000
            usage = consumed_token_usage(inputs["input_ids"].shape[1], output_tokens, bool(context))
            input_tokens = usage["input_tokens"]
            scores = scorer.score(record["answer"], answer)
            rows.append({"patient_id": record["patient_id"], "task": record["task"], "method": method,
                         "answer": answer, "reference": record["answer"], **utility_metrics(answer, record["answer"]),
                         "rouge1": scores["rouge1"].fmeasure, "rougeL": scores["rougeL"].fmeasure,
                         **usage,
                         "preprocessing_ms": preprocessing_ms, "generation_ms": generation_ms,
                         "total_ms": preprocessing_ms + generation_ms, "empty_selection": not bool(context),
                         "generation_hit_limit": output_tokens == args.max_new_tokens,
                         "cost": cost_estimate(input_tokens, output_tokens, args.input_usd_per_million,
                                               args.output_usd_per_million, preprocessing_ms / 1000, args.compute_usd_per_second)
                                 if configured_costs else None})
        summary = {method: {field: statistics.mean(row[field] for row in rows if row["method"] == method)
                            for field in ("token_f1", "distinctive_term_recall", "rouge1", "rougeL", "input_tokens", "output_tokens", "preprocessing_ms", "generation_ms", "total_ms", "empty_selection", "generation_hit_limit")}
                   for method in methods}
        write_report(args.output, {"manifest": dataset_manifest, "summary": summary, "rows": rows,
                                   "complete": index + 1 == len(records), "thermal": guard.stats(),
                                   "pipeline_order": "QA laya_plus_privacy uses cached raw-note selection then privacy; ClinicalPipeline separately supports privacy before selection."})
        print(f"QA: {index + 1}/{len(records)} patients", flush=True)


if __name__ == "__main__":
    from .thermal import exclusive_model_run
    with exclusive_model_run():
        main()

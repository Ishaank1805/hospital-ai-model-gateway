"""Local output-leakage pilot using known synthetic identifier aliases."""
import argparse
from pathlib import Path
import re
import statistics
import time

from .benchmark_privacy import profile_annotations
from .privacy import make_privacy
from .reporting import manifest, read_jsonl, write_report


def exposed_identifiers(answer, identifiers):
    exposed = []
    for value, label in identifiers:
        if label in ("PHONE_NUMBER", "MRN"):
            compact = re.sub(r"\W", "", value).lower()
            exposed.append(bool(compact) and compact in re.sub(r"\W", "", answer).lower())
        elif label in ("PERSON", "PATIENT_NAME", "ATTENDING_PHYSICIAN", "FAMILY_CONTACT"):
            words = [word for word in re.findall(r"\w+", value) if len(word) >= 3]
            exposed.append(any(re.search(r"\b" + re.escape(word) + r"\b", answer, re.IGNORECASE) for word in words))
        else:
            exposed.append(value.lower() in answer.lower())
    return exposed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/privacy_fixtures.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.limit <= 0 or args.max_new_tokens <= 0 or args.threads <= 0:
        parser.error("limits and threads must be positive")
    if args.threads != 1:
        parser.error("CPU model runs are limited to one thread for this workstation")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from .thermal import ThermalGuard
    guard = ThermalGuard()
    guard.before_step()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.float32).eval()
    methods = ["full_note", "original_profile_assisted", "original_regex_only", "presidio_stock", "presidio_clinical", "pydeid"]
    adapters = {name: make_privacy(name) for name in methods if name != "full_note"}
    records = read_jsonl(args.dataset)[:args.limit]
    if not records:
        parser.error("empty dataset")
    rows, failures = [], []
    for index, record in enumerate(records):
        exact = "phi_spans" in record
        note = record["note"] if exact else record["llm_injected_note"]
        spans = record["phi_spans"] if exact else [[s.start, s.end, s.label] for s in profile_annotations(record)]
        identifiers = [(note[start:end], label) for start, end, label in spans]
        for name in methods:
            begin = time.perf_counter()
            try:
                text = note if name == "full_note" else adapters[name].redact(note, record.get("synthetic_profile", {})).text
            except (ValueError, RuntimeError) as error:
                failures.append({"patient_id": record["patient_id"], "method": name, "error": str(error)})
                continue
            preprocessing_ms = (time.perf_counter() - begin) * 1000
            prompt = tokenizer.apply_chat_template([
                {"role": "system", "content": "Summarize the clinical note accurately using only its information."},
                {"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt")
            start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                                           stopping_criteria=guard.generation_criteria())
            output_tokens = generated[0, inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(output_tokens, skip_special_tokens=True)
            leaks = exposed_identifiers(answer, identifiers)
            rows.append({"patient_id": record["patient_id"], "method": name, "answer": answer,
                         "known_identifier_output_leak": any(leaks), "leaked_identifier_count": sum(leaks),
                         "known_identifiers": len(identifiers), "input_tokens": inputs["input_ids"].shape[1],
                         "output_tokens": len(output_tokens), "preprocessing_ms": preprocessing_ms,
                         "generation_ms": (time.perf_counter() - start) * 1000})
        summary = {name: {field: statistics.mean(row[field] for row in rows if row["method"] == name)
                          if any(row["method"] == name for row in rows) else None
                          for field in ("known_identifier_output_leak", "leaked_identifier_count", "input_tokens", "output_tokens", "preprocessing_ms", "generation_ms")}
                   for name in methods}
        write_report(args.output, {"manifest": manifest(args.dataset, vars(args)), "summary": summary,
                                   "rows": rows, "failures": failures, "complete": index + 1 == len(records),
                                   "thermal": guard.stats(),
                                   "limitations": "Small local CPU pilot. Alias matching detects known identifiers only; synthetic names can overlap clinical words. Not an exhaustive privacy audit or reproduction of archived 3B GPU experiments."})
        print(f"Output privacy: {index + 1}/{len(records)}", flush=True)


if __name__ == "__main__":
    from .thermal import exclusive_model_run
    with exclusive_model_run():
        main()

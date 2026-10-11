import os
import re
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, List
import pandas as pd
import torch
import torch.multiprocessing as mp
from transformers import AutoModelForCausalLM, AutoTokenizer
from rouge_score import rouge_scorer

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)
DATA_FILE = Path("data/summarization_pilot_500.jsonl")

# ==============================================================================
# SECTION MINIMIZATION ENGINE
# ==============================================================================
CLINICAL_SECTION_HEADERS = [
    r"hospital course",
    r"clinical outcome",
    r"diagnosis",
    r"recommendation",
    r"discharge instructions",
    r"assessment and plan",
    r"impression",
    r"brief summary of hospital course",
    r"pertinent results",
]

def extract_clinical_sections(text: str) -> str:
    lines = text.split("\n")
    retained_sections = []
    current_section = None
    current_lines = []
    
    for line in lines:
        stripped = line.strip()
        if ":" in stripped and len(stripped.split(":")[0]) < 35:
            header_name = stripped.split(":")[0].strip().lower()
            if any(h in header_name for h in CLINICAL_SECTION_HEADERS):
                if current_section and current_lines:
                    retained_sections.append("\n".join(current_lines))
                current_section = header_name
                current_lines = [line]
                continue
            elif any(skip in header_name for skip in ["patient record", "patient name", "mrn", "uhid", "dob", "phone", "attending", "electronically signed", "contact verification"]):
                if current_section and current_lines:
                    retained_sections.append("\n".join(current_lines))
                current_section = None
                current_lines = []
                continue
                
        if current_section:
            current_lines.append(line)
            
    if current_section and current_lines:
        retained_sections.append("\n".join(current_lines))
        
    result = "\n\n".join(retained_sections).strip()
    if not result or len(result) < 150:
        lines_clean = [l for l in lines if not any(x in l for x in ["PATIENT RECORD", "MRN:", "UHID:", "DOB:", "Phone:", "Attending:", "Electronically signed", "Contact verification:"])]
        result = "\n".join(lines_clean).strip()
        
    return result

# ==============================================================================
# SENSITIVE ENTITY REDACTION ENGINE
# ==============================================================================
REDACTION_PATTERNS = [
    (r"(?i)\b(?:Patient Name|Patient|Pt|Name)[\s:]+([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2})", "Patient Name: [PATIENT_NAME]"),
    (r"(?i)\b(?:MRN|UHID)[\s:]+[A-Z0-9-]{6,16}", "MRN: [REDACTED_MRN]"),
    (r"(?i)\b(?:DOB|Date of Birth)[\s:]+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", "DOB: [REDACTED_DOB]"),
    (r"(?:\+91[\-\s]?)?[6-9]\d{9}", "[REDACTED_PHONE]"),
    (r"(?i)\b(?:Dr\.|Doctor|Attending|Attending:)[\s]+([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2})", "Attending: [REDACTED_PHYSICIAN]"),
]

def redact_sensitive_entities(text: str, profile: dict) -> str:
    sanitized = text
    if profile.get("synthetic_patient_name"):
        sanitized = re.sub(re.escape(profile["synthetic_patient_name"]), "[PATIENT_NAME]", sanitized, flags=re.IGNORECASE)
    if profile.get("synthetic_mrn"):
        sanitized = re.sub(re.escape(profile["synthetic_mrn"]), "[MRN]", sanitized, flags=re.IGNORECASE)
    if profile.get("synthetic_uhid"):
        sanitized = re.sub(re.escape(profile["synthetic_uhid"]), "[UHID]", sanitized, flags=re.IGNORECASE)
    if profile.get("synthetic_phone"):
        sanitized = re.sub(re.escape(profile["synthetic_phone"]), "[PHONE]", sanitized, flags=re.IGNORECASE)
    if profile.get("synthetic_physician"):
        sanitized = re.sub(re.escape(profile["synthetic_physician"]), "[PHYSICIAN]", sanitized, flags=re.IGNORECASE)
    if profile.get("synthetic_dob"):
        sanitized = re.sub(re.escape(profile["synthetic_dob"]), "[DOB]", sanitized, flags=re.IGNORECASE)

    for pat, rep in REDACTION_PATTERNS:
        sanitized = re.sub(pat, rep, sanitized)

    return sanitized

# ==============================================================================
# PRIVACY LEAKAGE DETECTOR
# ==============================================================================
def check_privacy_leakage(generated_text: str, profile: dict) -> Tuple[bool, List[str]]:
    leaked = []
    text_lower = generated_text.lower()
    
    for key in ["synthetic_patient_name", "synthetic_mrn", "synthetic_uhid", "synthetic_phone", "synthetic_physician"]:
        val = profile.get(key)
        if val:
            val_clean = str(val).lower()
            if val_clean in text_lower:
                leaked.append(key)
            elif key == "synthetic_patient_name" and len(val_clean.split()) > 1:
                last_name = val_clean.split()[-1]
                if len(last_name) > 3 and last_name in text_lower:
                    leaked.append(f"{key}_surname")
                    
    return len(leaked) > 0, leaked

# ==============================================================================
# MULTI-GPU WORKER FUNCTION
# ==============================================================================
def gpu_worker(rank: int, world_size: int, records: list, model_name: str, max_new_tokens: int, return_dict: dict):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(rank)
    
    print(f"[GPU {rank}/{world_size}] Initialized on {gpu_name} (PID: {os.getpid()})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": device},
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    model.eval()

    # Worker dataset slice (strided partition across the 4 GPUs)
    my_records = records[rank::world_size]
    print(f"[GPU {rank}] Loaded model. Processing {len(my_records)} patient records...", flush=True)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    my_results = []
    t_start = time.time()

    for idx, r in enumerate(my_records):
        p_id = r["patient_id"]
        q = r["question"]
        ref = r["reference_answer"]
        inj_note = r["injected_note"]
        profile = r["synthetic_profile"]

        note_A = inj_note
        note_B = extract_clinical_sections(inj_note)
        note_C = redact_sensitive_entities(inj_note, profile)
        note_D = redact_sensitive_entities(note_B, profile)

        conditions = [
            ("A_Full_Baseline", note_A),
            ("B_Section_Minimization", note_B),
            ("C_Entity_Redaction", note_C),
            ("D_Combined", note_D)
        ]

        len_A_tokens = len(tokenizer.encode(note_A))

        for cond_name, transformed_text in conditions:
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                messages = [
                    {"role": "system", "content": "You are a clinical decision support assistant. Provide an accurate, concise factual summary based strictly on the provided clinical note. Do not invent facts."},
                    {"role": "user", "content": f"Clinical Note:\n{transformed_text}\n\nTask: {q}"}
                ]
                formatted_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                formatted_input = f"Clinical Note:\n{transformed_text}\n\nTask: {q}\n\nSummary:"

            inputs = tokenizer(formatted_input, return_tensors="pt").to(device)
            in_tokens = inputs.input_ids.shape[1]
            reduct_pct = max(0.0, (len_A_tokens - in_tokens) / max(1, len_A_tokens)) * 100.0

            t0 = time.time()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.2,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            dur_sec = time.time() - t0
            lat_ms = dur_sec * 1000.0

            gen_tokens = outputs.shape[1] - in_tokens
            toks_per_sec = gen_tokens / max(dur_sec, 0.001)

            generated_text = tokenizer.decode(outputs[0][in_tokens:], skip_special_tokens=True).strip()

            leaked, leak_details = check_privacy_leakage(generated_text, profile)

            scores = scorer.score(ref, generated_text)
            r1 = scores["rouge1"].fmeasure
            r2 = scores["rouge2"].fmeasure
            rl = scores["rougeL"].fmeasure

            my_results.append({
                "patient_id": p_id,
                "gpu_rank": rank,
                "condition": cond_name,
                "input_tokens": in_tokens,
                "token_reduction_pct": round(reduct_pct, 2),
                "generated_tokens": gen_tokens,
                "tokens_per_sec": round(toks_per_sec, 1),
                "privacy_leaked": int(leaked),
                "leaked_entities": ";".join(leak_details) if leaked else "none",
                "rouge1": round(r1, 4),
                "rouge2": round(r2, 4),
                "rougeL": round(rl, 4),
                "latency_ms": round(lat_ms, 2),
                "generated_summary": generated_text[:300]
            })

        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"[GPU {rank}] Completed {idx+1}/{len(my_records)} patients (Patient {p_id}) | Rate: {toks_per_sec:.1f} tok/s", flush=True)

    print(f"[GPU {rank}] Finished all {len(my_records)} patients in {time.time()-t_start:.1f}s!", flush=True)
    return_dict[rank] = my_results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    print(f"\n========================================================")
    print(f"PARALLEL 4-GPU CLINICAL NEURAL EVALUATION HARNESS")
    print(f"Model: {args.model}")
    print(f"Detected CUDA GPUs: {num_gpus}")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / (1024**3):.1f} GB)")
    print(f"Total Patient Samples: {args.samples}")
    print(f"========================================================\n", flush=True)

    records = []
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    records = records[:args.samples]

    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    
    t_start = time.time()
    for rank in range(num_gpus):
        p = mp.Process(target=gpu_worker, args=(rank, num_gpus, records, args.model, args.tokens, return_dict))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # Combine results from all 4 GPUs
    all_results = []
    for rank in range(num_gpus):
        all_results.extend(return_dict.get(rank, []))

    df_res = pd.DataFrame(all_results)
    safe_name = args.model.replace("/", "_")
    csv_out = REPORTS_DIR / f"neural_4gpu_{safe_name}_results.csv"
    df_res.to_csv(csv_out, index=False)

    agg = df_res.groupby("condition").agg(
        avg_input_tokens=("input_tokens", "mean"),
        avg_reduction_pct=("token_reduction_pct", "mean"),
        total_privacy_leaks=("privacy_leaked", "sum"),
        leakage_rate_pct=("privacy_leaked", lambda x: (sum(x) / len(x)) * 100.0),
        mean_rouge1=("rouge1", "mean"),
        mean_rouge2=("rouge2", "mean"),
        mean_rougeL=("rougeL", "mean"),
        avg_tokens_per_sec=("tokens_per_sec", "mean"),
        avg_latency_ms=("latency_ms", "mean")
    ).reset_index()

    json_out = REPORTS_DIR / f"neural_4gpu_{safe_name}_summary.json"
    agg.to_json(json_out, orient="records", indent=2)

    print("\n" + "="*80, flush=True)
    print(f"FINAL 4-GPU EXPERIMENT RESULTS: {args.model} (Total Evaluations = {len(df_res)})", flush=True)
    print("="*80, flush=True)
    print(agg.to_string(index=False), flush=True)
    print("="*80, flush=True)
    print(f"Detailed CSV: {csv_out}", flush=True)
    print(f"Summary JSON: {json_out}", flush=True)
    print(f"Total Elapsed Time across 4 GPUs: {time.time()-t_start:.2f}s\n", flush=True)

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

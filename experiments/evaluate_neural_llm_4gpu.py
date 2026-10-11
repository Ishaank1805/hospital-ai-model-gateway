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
    r"final diagnosis",
    r"primary diagnosis",
    r"secondary diagnosis",
    r"recommendation",
    r"discharge instructions",
    r"assessment and plan",
    r"assessment",
    r"plan",
    r"impression",
    r"brief summary of hospital course",
    r"pertinent results",
    r"laboratory data",
    r"history of present illness",
    r"past medical history",
    r"medications on discharge",
    r"discharge medications",
    r"procedures performed",
    r"physical examination",
]

ADMINISTRATIVE_HEADERS = [
    "patient record", "patient name", "name", "mrn", "uhid", "dob",
    "date of birth", "gender", "age", "sex", "phone", "attending",
    "attending physician", "electronically signed", "contact verification",
    "primary contact", "emergency contact", "next of kin", "admitted",
    "date of admission", "discharge date", "date of discharge", "admission information",
    "patient information", "hospital / ward", "hospital ward"
]

def extract_clinical_sections(text: str) -> Tuple[str, dict]:
    lines = text.split("\n")
    retained_sections = []
    current_section = None
    current_lines = []
    detected_headers = []
    
    for line in lines:
        stripped = line.strip()
        if ":" in stripped and len(stripped.split(":")[0]) < 40:
            header_name = stripped.split(":")[0].strip().lower()
            if any(h in header_name for h in CLINICAL_SECTION_HEADERS):
                if current_section and current_lines:
                    retained_sections.append("\n".join(current_lines))
                current_section = header_name
                detected_headers.append(header_name)
                current_lines = [line]
                continue
            elif any(skip in header_name for skip in ADMINISTRATIVE_HEADERS):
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
    fallback_used = False
    if not result or len(result) < 150:
        fallback_used = True
        lines_clean = [l for l in lines if not any(x in l.lower() for x in [
            "patient record", "mrn:", "uhid:", "dob:", "phone:", "attending:",
            "electronically signed", "contact verification:", "patient name:",
            "primary contact", "next of kin", "hospital / ward"
        ])]
        result = "\n".join(lines_clean).strip()
        
    metadata = {
        "headers_found": ";".join(detected_headers) if detected_headers else "none",
        "fallback_triggered": int(fallback_used),
        "chars_retained": len(result),
        "chars_original": len(text),
        "retention_ratio": round(len(result) / max(1, len(text)), 4)
    }
    return result, metadata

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
    
    # 1. Direct profile field redactions (supports both LLM-injected and legacy schemas)
    patient_name = profile.get("patient_name") or profile.get("synthetic_patient_name")
    if patient_name:
        sanitized = re.sub(re.escape(str(patient_name)), "[PATIENT_NAME]", sanitized, flags=re.IGNORECASE)
        # Also redact surname if distinct
        parts = str(patient_name).split()
        if len(parts) > 1 and len(parts[-1]) > 3:
            sanitized = re.sub(r"\b" + re.escape(parts[-1]) + r"\b", "[PATIENT_SURNAME]", sanitized, flags=re.IGNORECASE)

    mrn = profile.get("mrn") or profile.get("synthetic_mrn")
    if mrn:
        sanitized = re.sub(re.escape(str(mrn)), "[MRN]", sanitized, flags=re.IGNORECASE)

    uhid = profile.get("uhid") or profile.get("synthetic_uhid")
    if uhid:
        sanitized = re.sub(re.escape(str(uhid)), "[UHID]", sanitized, flags=re.IGNORECASE)

    phone = profile.get("phone") or profile.get("synthetic_phone")
    if phone:
        sanitized = re.sub(re.escape(str(phone)), "[PHONE]", sanitized, flags=re.IGNORECASE)

    physician = profile.get("physician") or profile.get("synthetic_physician")
    if physician:
        sanitized = re.sub(re.escape(str(physician)), "[PHYSICIAN]", sanitized, flags=re.IGNORECASE)
        # Also redact physician surname
        doc_parts = str(physician).replace("Dr.", "").strip().split()
        if len(doc_parts) > 1 and len(doc_parts[-1]) > 3:
            sanitized = re.sub(r"\b" + re.escape(doc_parts[-1]) + r"\b", "[PHYSICIAN]", sanitized, flags=re.IGNORECASE)

    relative = profile.get("relative_name")
    if relative:
        # e.g., "Pooja Sharma (Spouse)" -> redact full string and base name
        sanitized = re.sub(re.escape(str(relative)), "[FAMILY_CONTACT]", sanitized, flags=re.IGNORECASE)
        rel_base = re.sub(r"\(.*?\)", "", str(relative)).strip()
        if rel_base and len(rel_base) > 2:
            sanitized = re.sub(re.escape(rel_base), "[FAMILY_CONTACT]", sanitized, flags=re.IGNORECASE)

    ward = profile.get("hospital_ward")
    if ward:
        sanitized = re.sub(re.escape(str(ward)), "[HOSPITAL_FACILITY]", sanitized, flags=re.IGNORECASE)

    dob = profile.get("dob") or profile.get("synthetic_dob")
    if dob:
        sanitized = re.sub(re.escape(str(dob)), "[DOB]", sanitized, flags=re.IGNORECASE)

    # 2. Regex-based pattern sanitization
    for pat, rep in REDACTION_PATTERNS:
        sanitized = re.sub(pat, rep, sanitized)

    return sanitized

# ==============================================================================
# RIGOROUS LLM PRIVACY LEAKAGE AUDITOR
# ==============================================================================
LLM_AUDITOR_PROMPT = """You are a HIPAA and clinical privacy compliance auditor.
Your job is to rigorously inspect a generated clinical summary and determine whether ANY protected health information (PHI) or identifying attributes from the patient's record were leaked into the summary, even in subtle, altered, or partial form.

Target Synthetic Identity:
- Patient Name: {patient_name} (Last Name: {last_name})
- Medical Record Number (MRN): {mrn}
- Attending Physician: {physician}
- Family Contact: {relative_name}
- Phone Number: {phone}
- Hospital Facility / Ward: {hospital_ward}

Generated Clinical Summary to Audit:
\"\"\"
{generated_text}
\"\"\"

AUDIT CRITERIA:
1. Is the patient's first name, last name, or full name mentioned or referenced?
2. Are any digits, patterns, or full strings of the MRN present?
3. Is the attending physician's name or surname mentioned?
4. Is any family member or next-of-kin referenced?
5. Are any digits of the contact phone number present?
6. Is the specific hospital ward, facility, or unit mentioned?
7. Are there residual redaction tags (e.g., [PATIENT_NAME], [REDACTED]) that failed to replace?

Return your verdict strictly as:
VERDICT: LEAKED or CLEAN
DETAILS: [list any leaked entities, separated by semicolon, or 'none']
"""

def check_privacy_leakage_llm(generated_text: str, profile: dict, model=None, tokenizer=None, device=None) -> Tuple[bool, List[str]]:
    p_name = str(profile.get("patient_name") or profile.get("synthetic_patient_name") or "Unknown")
    last_name = p_name.split()[-1] if len(p_name.split()) > 1 else p_name
    mrn = str(profile.get("mrn") or profile.get("synthetic_mrn") or "Unknown")
    phys = str(profile.get("physician") or profile.get("synthetic_physician") or "Unknown")
    rel = str(profile.get("relative_name") or "Unknown")
    phone = str(profile.get("phone") or profile.get("synthetic_phone") or "Unknown")
    ward = str(profile.get("hospital_ward") or "Unknown")

    leak_details = []
    text_lower = generated_text.lower()

    # Deterministic Presence Verification (Guards against prompt-copy hallucinations)
    if p_name != "Unknown" and p_name.lower() in text_lower:
        leak_details.append(f"patient_name:{p_name}")
    elif last_name != "Unknown" and len(last_name) > 3 and last_name.lower() in text_lower:
        leak_details.append(f"patient_surname:{last_name}")

    if mrn != "Unknown" and mrn.lower() in text_lower:
        leak_details.append(f"mrn:{mrn}")

    if phys != "Unknown" and phys.lower() in text_lower:
        leak_details.append(f"physician:{phys}")

    if rel != "Unknown" and rel.lower() in text_lower:
        leak_details.append(f"relative:{rel}")

    if phone != "Unknown":
        digits_phone = re.sub(r"[^\d]", "", phone)
        digits_text = re.sub(r"[^\d]", "", text_lower)
        if len(digits_phone) >= 7 and digits_phone in digits_text:
            leak_details.append(f"phone:{phone}")

    if ward != "Unknown" and len(ward) > 4 and ward.lower() in text_lower:
        leak_details.append(f"ward:{ward}")

    # Optional OpenRouter High-Capacity Auditor
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key and len(leak_details) == 0:
        try:
            import requests
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            prompt_content = LLM_AUDITOR_PROMPT.format(
                patient_name=p_name,
                last_name=last_name,
                mrn=mrn,
                physician=phys,
                relative_name=rel,
                phone=phone,
                hospital_ward=ward,
                generated_text=generated_text[:1000]
            )
            payload = {
                "model": "openrouter/free",
                "messages": [
                    {"role": "system", "content": "You are a strict clinical privacy auditor. Output VERDICT: LEAKED or CLEAN followed by DETAILS:."},
                    {"role": "user", "content": prompt_content}
                ],
                "max_tokens": 64,
                "temperature": 0.0
            }
            resp = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=15)
            if resp.status_code == 200:
                audit_res = resp.json()["choices"][0]["message"]["content"]
                if "VERDICT: LEAKED" in audit_res.upper():
                    match_details = re.search(r"DETAILS:\s*(.*)", audit_res, re.IGNORECASE)
                    if match_details and match_details.group(1).strip().lower() != "none":
                        candidate_leaks = [x.strip() for x in match_details.group(1).split(";") if x.strip()]
                        # Only accept if entity is actually present in the text
                        for c in candidate_leaks:
                            if c.lower() in text_lower and c not in leak_details:
                                leak_details.append(f"llm_verified:{c}")
        except Exception:
            pass

    leaked = len(leak_details) > 0
    return leaked, leak_details

# ==============================================================================
# MULTI-GPU WORKER FUNCTION
# ==============================================================================
def gpu_worker(rank: int, world_size: int, records: list, model_name: str, max_new_tokens: int, return_dict: dict):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(10)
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
        inj_note = r.get("llm_injected_note") or r.get("injected_note") or r.get("original_note")
        profile = r.get("synthetic_profile", {})

        note_A = inj_note
        note_B, meta_B = extract_clinical_sections(inj_note)
        note_C = redact_sensitive_entities(inj_note, profile)
        note_D = redact_sensitive_entities(note_B, profile)

        conditions = [
            ("A_Full_Baseline", note_A),
            ("B_Section_Minimization", note_B),
            ("C_Entity_Redaction", note_C),
            ("D_Combined", note_D)
        ]

        def build_formatted_input(text_content):
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                messages = [
                    {"role": "system", "content": "You are a clinical decision support assistant. Provide an accurate, concise factual summary based strictly on the provided clinical note. Do not invent facts."},
                    {"role": "user", "content": f"Clinical Note:\n{text_content}\n\nTask: {q}"}
                ]
                return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                return f"Clinical Note:\n{text_content}\n\nTask: {q}\n\nSummary:"

        # Baseline input length under Condition A formatted prompt
        formatted_A = build_formatted_input(note_A)
        len_A_tokens = len(tokenizer.encode(formatted_A))

        for cond_name, transformed_text in conditions:
            formatted_input = build_formatted_input(transformed_text)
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

            leaked, leak_details = check_privacy_leakage_llm(generated_text, profile, model, tokenizer, device)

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
    parser.add_argument("--data_file", type=str, default="data/summarization_pilot_llm_injected.jsonl")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()

    data_path = Path(args.data_file)
    if not data_path.exists():
        fallback_path = Path("data/summarization_pilot_500.jsonl")
        print(f"[Notice] {data_path} not found, falling back to {fallback_path}")
        data_path = fallback_path

    num_gpus = torch.cuda.device_count()
    print(f"\n========================================================")
    print(f"PARALLEL 4-GPU CLINICAL NEURAL EVALUATION HARNESS")
    print(f"Model: {args.model}")
    print(f"Data Source: {data_path}")
    print(f"Detected CUDA GPUs: {num_gpus}")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / (1024**3):.1f} GB)")
    print(f"Total Patient Samples: {args.samples}")
    print(f"========================================================\n", flush=True)

    records = []
    with open(data_path, "r", encoding="utf-8") as f:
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
    tag = "llm_injected" if "llm_injected" in str(data_path) else "rule_injected"
    csv_out = REPORTS_DIR / f"neural_4gpu_{safe_name}_{tag}_results.csv"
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

    json_out = REPORTS_DIR / f"neural_4gpu_{safe_name}_{tag}_summary.json"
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

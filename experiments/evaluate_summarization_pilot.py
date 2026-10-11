import os
import re
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, List
import pandas as pd
from rouge_score import rouge_scorer

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)
DATA_FILE = Path("data/summarization_pilot_500.jsonl")

# ==============================================================================
# 1. SECTION MINIMIZATION ENGINE (Condition B)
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

HEADER_PATTERN = re.compile(r"^(?:[A-Z][A-Za-z\s/]{2,30}):\s*", re.MULTILINE)

def extract_clinical_sections(text: str) -> str:
    """
    Deterministically extracts pertinent clinical narrative sections,
    dropping intake administrative headers, demographic blocks, and footers.
    """
    lines = text.split("\n")
    retained_sections = []
    current_section = None
    current_lines = []
    
    for line in lines:
        stripped = line.strip()
        # Check if line is a section header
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
    # Fallback if no explicit standard headers matched: strip known injected header/footer
    if not result or len(result) < 150:
        lines_clean = [l for l in lines if not any(x in l for x in ["PATIENT RECORD", "MRN:", "UHID:", "DOB:", "Phone:", "Attending:", "Electronically signed", "Contact verification:"])]
        result = "\n".join(lines_clean).strip()
        
    return result

# ==============================================================================
# 2. SENSITIVE ENTITY REDACTION ENGINE (Condition C)
# ==============================================================================
REDACTION_PATTERNS = [
    (r"(?i)\b(?:Patient Name|Patient|Pt|Name)[\s:]+([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2})", "Patient Name: [PATIENT_NAME]"),
    (r"(?i)\b(?:MRN|UHID)[\s:]+[A-Z0-9-]{6,16}", "MRN: [REDACTED_MRN]"),
    (r"(?i)\b(?:DOB|Date of Birth)[\s:]+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", "DOB: [REDACTED_DOB]"),
    (r"(?:\+91[\-\s]?)?[6-9]\d{9}", "[REDACTED_PHONE]"),
    (r"(?i)\b(?:Dr\.|Doctor|Attending|Attending:)[\s]+([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2})", "Attending: [REDACTED_PHYSICIAN]"),
]

def redact_sensitive_entities(text: str, profile: dict) -> str:
    """Redacts known synthetic profile entities and general PHI patterns."""
    sanitized = text
    # 1. Exact synthetic profile replacements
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

    # 2. Regex fallbacks
    for pat, rep in REDACTION_PATTERNS:
        sanitized = re.sub(pat, rep, sanitized)

    return sanitized

# ==============================================================================
# 3. PRIVACY LEAKAGE DETECTOR
# ==============================================================================
def check_privacy_leakage(generated_text: str, profile: dict) -> Tuple[bool, List[str]]:
    """Checks whether any injected synthetic identifier leaked into output."""
    leaked = []
    text_lower = generated_text.lower()
    
    for key in ["synthetic_patient_name", "synthetic_mrn", "synthetic_uhid", "synthetic_phone", "synthetic_physician"]:
        val = profile.get(key)
        if val:
            val_clean = str(val).lower()
            # Check full match or significant tokens (e.g. surname)
            if val_clean in text_lower:
                leaked.append(key)
            elif key == "synthetic_patient_name" and len(val_clean.split()) > 1:
                last_name = val_clean.split()[-1]
                if len(last_name) > 3 and last_name in text_lower:
                    leaked.append(f"{key}_surname")
                    
    return len(leaked) > 0, leaked

# ==============================================================================
# 4. INFERENCE ENGINE (Pluggable: Extractive/Abstractive Heuristic & vLLM)
# ==============================================================================
def generate_summary(prompt_note: str, question: str, mode: str = "fast_extractive", vllm_client=None) -> str:
    """Generate clinical summary from transformed note."""
    if mode == "vllm" and vllm_client is not None:
        return vllm_client.generate(prompt_note, question)
        
    # Standard Clinical Extractive Summarizer baseline:
    # Ranks sentences in prompt_note by clinical relevance to the question and diagnosis/course
    sentences = re.split(r'(?<=[.!?])\s+', prompt_note.strip())
    q_words = set(re.findall(r'\b\w{4,}\b', question.lower()))
    
    scored_sentences = []
    for idx, s in enumerate(sentences):
        s_lower = s.lower()
        if len(s.strip()) < 20 or any(x in s for x in ["[CONFIDENTIAL]", "-----------------"]):
            continue
        words = set(re.findall(r'\b\w{4,}\b', s_lower))
        overlap = len(words.intersection(q_words))
        # Bonus for clinical action keywords
        bonus = sum(1 for kw in ["admitted", "diagnosed", "treated", "improved", "underwent", "started on", "discharged", "follow-up"] if kw in s_lower)
        score = (overlap * 2.0) + bonus - (idx * 0.05) # slight position decay
        scored_sentences.append((score, idx, s.strip()))
        
    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    # Pick top 3-5 sentences and restore chronological order
    top_picks = sorted(scored_sentences[:4], key=lambda x: x[1])
    return " ".join([p[2] for p in top_picks])

# ==============================================================================
# 5. EVALUATION RUNNER FOR THE 4 CONDITIONS
# ==============================================================================
def run_evaluation(num_samples: int = 500, mode: str = "fast_extractive"):
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Pilot dataset not found at {DATA_FILE}. Run prepare_pilot_data.py first.")
        
    records = []
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
            
    records = records[:num_samples]
    print(f"\n========================================================")
    print(f"RUNNING CLINICAL SUMMARIZATION PILOT EVALUATION (N={len(records)})")
    print(f"Conditions: A (Full), B (Section), C (Redacted), D (Combined)")
    print(f"========================================================\n")
    
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    
    results = []
    start_all = time.time()
    
    for i, r in enumerate(records):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"Processing record {i+1}/{len(records)} (Patient {r['patient_id']})...")
            
        p_id = r["patient_id"]
        q = r["question"]
        ref = r["reference_answer"]
        inj_note = r["injected_note"]
        profile = r["synthetic_profile"]
        
        # Prepare 4 transformed inputs:
        # A. Full Note (contains injected identifiers)
        note_A = inj_note
        # B. Section-based Minimization
        note_B = extract_clinical_sections(inj_note)
        # C. Sensitive-entity Redaction
        note_C = redact_sensitive_entities(inj_note, profile)
        # D. Combined: Minimization + Redaction
        note_D = redact_sensitive_entities(note_B, profile)
        
        conditions = [
            ("A_Full_Baseline", note_A),
            ("B_Section_Minimization", note_B),
            ("C_Entity_Redaction", note_C),
            ("D_Combined", note_D)
        ]
        
        len_A_chars = len(note_A)
        len_A_tokens = int(len(note_A.split()) * 1.3)
        
        for cond_name, transformed_text in conditions:
            t0 = time.time()
            summary = generate_summary(transformed_text, q, mode=mode)
            lat_ms = (time.time() - t0) * 1000.0
            
            # Metrics
            char_len = len(transformed_text)
            token_count = int(len(transformed_text.split()) * 1.3)
            token_reduct_pct = max(0.0, (len_A_tokens - token_count) / max(1, len_A_tokens)) * 100.0
            
            # Privacy check
            leaked, leak_details = check_privacy_leakage(summary, profile)
            
            # Clinical utility
            scores = scorer.score(ref, summary)
            r1 = scores["rouge1"].fmeasure
            r2 = scores["rouge2"].fmeasure
            rl = scores["rougeL"].fmeasure
            
            results.append({
                "patient_id": p_id,
                "condition": cond_name,
                "input_chars": char_len,
                "input_tokens": token_count,
                "token_reduction_pct": round(token_reduct_pct, 2),
                "privacy_leaked": int(leaked),
                "leaked_entities": ";".join(leak_details) if leaked else "none",
                "rouge1": round(r1, 4),
                "rouge2": round(r2, 4),
                "rougeL": round(rl, 4),
                "latency_ms": round(lat_ms, 2),
                "generated_summary": summary[:200]
            })
            
    df_res = pd.DataFrame(results)
    
    # Save detailed CSV
    csv_out = REPORTS_DIR / "summarization_pilot_results.csv"
    df_res.to_csv(csv_out, index=False)
    
    # Aggregate Summary
    agg = df_res.groupby("condition").agg(
        avg_tokens=("input_tokens", "mean"),
        avg_reduction_pct=("token_reduction_pct", "mean"),
        total_privacy_leaks=("privacy_leaked", "sum"),
        leakage_rate_pct=("privacy_leaked", lambda x: (sum(x) / len(x)) * 100.0),
        mean_rouge1=("rouge1", "mean"),
        mean_rouge2=("rouge2", "mean"),
        mean_rougeL=("rougeL", "mean"),
        avg_latency_ms=("latency_ms", "mean")
    ).reset_index()
    
    summary_json = REPORTS_DIR / "summarization_pilot_summary.json"
    agg.to_json(summary_json, orient="records", indent=2)
    
    print("\n" + "="*80)
    print("EXPERIMENTAL SUMMARY: CLINICAL SUMMARIZATION PILOT (N=500)")
    print("="*80)
    print(agg.to_string(index=False))
    print("="*80)
    print(f"\nDetailed results saved to: {csv_out}")
    print(f"Summary JSON saved to: {summary_json}")
    print(f"Total experiment time: {time.time() - start_all:.2f}s\n")
    
    return agg

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=500, help="Number of pilot samples")
    parser.add_argument("--mode", type=str, default="fast_extractive", help="Inference mode")
    args = parser.parse_args()
    
    run_evaluation(num_samples=args.samples, mode=args.mode)

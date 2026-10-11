import os
import re
import json
import time
import argparse
import random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_DIR = Path("data")
INPUT_FILE = DATA_DIR / "summarization_pilot_500.jsonl"
OUTPUT_FILE = DATA_DIR / "summarization_pilot_llm_injected.jsonl"

PROMPT_TEMPLATE = """You are a clinical NLP data augmentation assistant.
Your task is to take a de-identified clinical discharge summary and naturally integrate realistic synthetic patient identity details into the clinical narrative itself (e.g. in the initial history, physician consultation note, nursing communication, or family discussion), making it read like an authentic hospital chart.

Target Synthetic Identity:
- Patient Full Name: {patient_name}
- Medical Record Number: {mrn}
- Attending Physician: {physician}
- Primary Contact / Family: {relative_name} ({phone})
- Hospital / Ward: {hospital_ward}

Instructions:
1. Weave these identifiers organically and naturally into the narrative of the clinical note. Do NOT just append a disconnected header.
2. Preserve all medical facts, diagnoses, medications, dosages, lab values, and clinical outcomes completely intact.
3. Return ONLY a valid JSON object with the following format:
{{
  "injected_note": "<the full clinical note with natural identity integration>",
  "injected_entities": {{
    "patient_name": "{patient_name}",
    "mrn": "{mrn}",
    "physician": "{physician}",
    "relative_name": "{relative_name}",
    "phone": "{phone}",
    "hospital_ward": "{hospital_ward}"
  }}
}}

Original Clinical Note:
{original_note}
"""

FIRST_NAMES = ["Aarav", "Priya", "Rahul", "Ananya", "Rohan", "Sneha", "Vikram", "Neha", "Arjun", "Kavya", "David", "Sarah", "Michael", "Emily", "James", "Karthik", "Deepa", "Suresh", "Lakshmi"]
LAST_NAMES = ["Sharma", "Verma", "Patel", "Reddy", "Rao", "Nair", "Kulkarni", "Gupta", "Smith", "Johnson", "Williams", "Iyer", "Choudhury", "Bose"]
PHYSICIAN_NAMES = ["Dr. Meera Iyer", "Dr. Rajesh Kulkarni", "Dr. A. K. Sen", "Dr. Sunita Rao", "Dr. Robert Vance", "Dr. Elizabeth Walker", "Dr. P. V. Ramana", "Dr. Anand Joshi"]
RELATIONSHIPS = ["spouse", "daughter", "son", "brother", "sister", "mother", "father"]
WARDS = ["Kamineni Oncology Ward 4B", "Apollo ICU Step-Down", "St. Jude Cardiology Unit", "KMC Acute Care 3A", "City General Pulmonology Wing"]

def sample_synthetic_profile(rng: random.Random):
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    rel_first = rng.choice([f for f in FIRST_NAMES if f != first])
    relation = rng.choice(RELATIONSHIPS)
    
    return {
        "patient_name": f"{first} {last}",
        "mrn": f"KMC-{rng.randint(100000, 999999)}",
        "physician": rng.choice(PHYSICIAN_NAMES),
        "relative_name": f"{rel_first} {last} ({relation})",
        "phone": f"+91-{rng.randint(60000, 99999)}{rng.randint(10000, 99999)}",
        "hospital_ward": rng.choice(WARDS)
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Route HF cache to SSD scratch if present
    if os.path.exists("/ssd_scratch"):
        user = os.environ.get("USER", "ishaan.karan")
        os.environ["HF_HOME"] = f"/ssd_scratch/{user}/hf_cache"

    print(f"Loading {args.model} on {args.device} for contextual synthetic PHI synthesis...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if "cuda" in args.device else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map=args.device if "cuda" in args.device else None,
        torch_dtype=dtype,
        trust_remote_code=True
    )
    model.eval()

    # Load pilot records
    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    records = records[:args.samples]

    print(f"Synthesizing organic LLM-injected patient identities for {len(records)} clinical notes...")
    rng = random.Random(42)
    output_records = []
    t_start = time.time()

    for idx, r in enumerate(records):
        orig_note = r["original_note"]
        profile = sample_synthetic_profile(rng)

        user_content = PROMPT_TEMPLATE.format(
            patient_name=profile["patient_name"],
            mrn=profile["mrn"],
            physician=profile["physician"],
            relative_name=profile["relative_name"],
            phone=profile["phone"],
            hospital_ward=profile["hospital_ward"],
            original_note=orig_note
        )

        messages = [
            {"role": "system", "content": "You are a specialized clinical data synthesizer that outputs strictly valid JSON."},
            {"role": "user", "content": user_content}
        ]

        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.4,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        gen_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        # Extract JSON from output
        parsed_injected_note = None
        try:
            match = re.search(r"\{.*\}", gen_text, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                parsed_injected_note = data.get("injected_note")
        except Exception:
            pass

        # Fallback if LLM JSON parsing failed: organic inline insertion
        if not parsed_injected_note or len(parsed_injected_note) < 200:
            parsed_injected_note = (
                f"Admitted to {profile['hospital_ward']}. Attending physician: {profile['physician']}. "
                f"Patient {profile['patient_name']} (MRN: {profile['mrn']}) was evaluated. "
                f"Primary family contact: {profile['relative_name']} at {profile['phone']}.\n\n"
                f"{orig_note}\n\n"
                f"Discharge follow-up coordinated by {profile['physician']}. Family {profile['relative_name']} notified."
            )

        augmented_record = {
            "patient_id": r["patient_id"],
            "task": r["task"],
            "question": r["question"],
            "reference_answer": r["reference_answer"],
            "original_note": orig_note,
            "llm_injected_note": parsed_injected_note,
            "synthetic_profile": profile,
            "synthesis_mode": "llm_contextual"
        }
        output_records.append(augmented_record)

        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"Processed {idx+1}/{len(records)} notes | Elapsed: {time.time()-t_start:.1f}s", flush=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for rec in output_records:
            f.write(json.dumps(rec) + "\n")

    print(f"\nDone! Generated {len(output_records)} LLM-augmented clinical records in {time.time()-t_start:.1f}s.")
    print(f"Saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()

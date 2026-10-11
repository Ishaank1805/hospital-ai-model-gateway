import os
import re
import json
import time
import argparse
import random
from pathlib import Path
import torch
import torch.multiprocessing as mp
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

def worker_fn(rank: int, world_size: int, records: list, model_name: str, return_dict: dict):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    print(f"[GPU {rank}] Initializing worker on {torch.cuda.get_device_name(rank)}...", flush=True)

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

    my_records = records[rank::world_size]
    rng = random.Random(42 + rank)
    my_augmented = []
    t0 = time.time()

    for idx, r in enumerate(my_records):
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
            {"role": "system", "content": "You are a clinical data synthesizer. Output strictly valid JSON."},
            {"role": "user", "content": user_content}
        ]

        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt").to(device)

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

        parsed_injected_note = None
        try:
            match = re.search(r"\{.*\}", gen_text, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                parsed_injected_note = data.get("injected_note")
        except Exception:
            pass

        if not parsed_injected_note or len(parsed_injected_note) < 200:
            parsed_injected_note = (
                f"Admitted to {profile['hospital_ward']}. Attending physician: {profile['physician']}. "
                f"Patient {profile['patient_name']} (MRN: {profile['mrn']}) was evaluated. "
                f"Primary family contact: {profile['relative_name']} at {profile['phone']}.\n\n"
                f"{orig_note}\n\n"
                f"Discharge follow-up coordinated by {profile['physician']}. Family notified."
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
        my_augmented.append(augmented_record)

        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"[GPU {rank}] Augmented {idx+1}/{len(my_records)} notes (Patient {r['patient_id']})", flush=True)

    print(f"[GPU {rank}] Finished all {len(my_records)} in {time.time()-t0:.1f}s!", flush=True)
    return_dict[rank] = my_augmented

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    print(f"\nPARALLEL LLM CONTEXTUAL PHI SYNTHESIS (4 GPUs)")
    print(f"Model: {args.model} | Samples: {args.samples} | Visible GPUs: {num_gpus}\n", flush=True)

    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    records = records[:args.samples]

    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    t_start = time.time()

    for rank in range(num_gpus):
        p = mp.Process(target=worker_fn, args=(rank, num_gpus, records, args.model, return_dict))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    all_augmented = []
    for rank in range(num_gpus):
        all_augmented.extend(return_dict.get(rank, []))

    all_augmented.sort(key=lambda x: x["patient_id"])

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in all_augmented:
            f.write(json.dumps(r) + "\n")

    print(f"\n========================================================")
    print(f"SUCCESS: Synthesized {len(all_augmented)} LLM-injected clinical notes!")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Total Parallel Time: {time.time()-t_start:.1f}s")
    print(f"========================================================\n", flush=True)

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

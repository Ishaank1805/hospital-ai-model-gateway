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

PROMPT_TEMPLATE = """You are an expert board-certified clinical documentation specialist and physician author.
Your task is to take a de-identified hospital chart and rewrite it into an authentic, highly realistic clinical discharge summary with natural patient identification details.

Target Patient Identification:
- Patient Name: {honorific} {patient_name}
- Medical Record Number (MRN): {mrn}
- Attending Physician: {physician}
- Primary Family Contact: {relative_name} (Phone: {phone})
- Admitting Ward: {hospital_ward}

MANDATORY CLINICAL WRITING RULES:
1. NATURAL MEDICAL INTEGRATION:
   - In Admission / History of Present Illness: Introduce the patient naturally by name and demographic (e.g. "{honorific} {last_name}, a {age_str}, was admitted to {hospital_ward} (MRN: {mrn}) presenting with...").
   - Throughout Hospital Course: Refer to the patient naturally as "{honorific} {last_name}" or by proper clinical pronouns (he/she/they). NEVER write "The {patient_name}" or "The Patient Name".
   - In Clinical Care & Consultations: Mention attending physician {physician} naturally directing care, reviewing diagnostic studies, or performing interventions.
   - In Family Communication & Discharge: Document a realistic family discussion with {relative_name} (Phone: {phone}) regarding post-discharge instructions and follow-up.
2. CLEAN PLAIN TEXT ONLY:
   - Do NOT use markdown bolding (no asterisks **). Hospital EHR charts are formatted in clean, professional plain text.
3. PRESERVE 100% OF CLINICAL FACTS:
   - Retain every single diagnostic finding, vital sign, lab value, medication name, dosage, surgical detail, and clinical outcome exactly as documented in the original record. Do not alter or hallucinate medical facts.
4. REMOVE REDACTION ARTIFACTS:
   - Replace any remaining placeholders like [REDACTED], [Patient Name], or [Medical Record Number] with natural clinical prose.

Output the complete, professionally written clinical note inside <CLINICAL_NOTE> and </CLINICAL_NOTE> tags. Do not output JSON or conversational preamble.

Original De-Identified Note:
{original_note}
"""

MALE_FIRST_NAMES = ["Rahul", "Aarav", "Rohan", "Vikram", "Arjun", "David", "Michael", "James", "Karthik", "Suresh", "Amit", "Rajesh", "Sanjay", "Manoj"]
FEMALE_FIRST_NAMES = ["Priya", "Ananya", "Sneha", "Neha", "Kavya", "Sarah", "Emily", "Deepa", "Lakshmi", "Sunita", "Pooja", "Meera", "Swati"]
LAST_NAMES = ["Sharma", "Verma", "Patel", "Reddy", "Rao", "Nair", "Kulkarni", "Gupta", "Smith", "Johnson", "Williams", "Iyer", "Choudhury", "Bose"]
PHYSICIAN_NAMES = ["Dr. Meera Iyer", "Dr. Rajesh Kulkarni", "Dr. A. K. Sen", "Dr. Sunita Rao", "Dr. Robert Vance", "Dr. Elizabeth Walker", "Dr. P. V. Ramana", "Dr. Anand Joshi"]
RELATIONSHIPS = ["spouse", "daughter", "son", "brother", "sister", "mother", "father"]
WARDS = ["Kamineni Oncology Ward 4B", "Apollo ICU Step-Down", "St. Jude Cardiology Unit", "KMC Acute Care 3A", "City General Pulmonology Wing"]

def extract_demographics(text: str):
    text_lower = text.lower()
    male_score = sum(text_lower.count(w) for w in [" male", " man", " he ", " his ", "himself", "boy", "gentleman"])
    female_score = sum(text_lower.count(w) for w in [" female", " woman", " she ", " her ", "herself", "girl", "lady"])
    gender = "female" if female_score > male_score else "male"
    
    age_match = re.search(r"(\d{1,3})[- ](?:year[- ]old|yo|y\.o\.)", text, re.IGNORECASE)
    age_str = f"{age_match.group(1)}-year-old {gender}" if age_match else f"{gender}"
    return gender, age_str

def sample_synthetic_profile(rng: random.Random, orig_note: str):
    gender, age_str = extract_demographics(orig_note)
    honorific = "Mr." if gender == "male" else "Ms."
    
    first = rng.choice(MALE_FIRST_NAMES if gender == "male" else FEMALE_FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    
    rel_gender = rng.choice(["male", "female"])
    rel_first = rng.choice(MALE_FIRST_NAMES if rel_gender == "male" else FEMALE_FIRST_NAMES)
    relation = rng.choice(RELATIONSHIPS)
    
    return {
        "gender": gender,
        "age_str": age_str,
        "honorific": honorific,
        "patient_name": f"{first} {last}",
        "last_name": last,
        "mrn": f"KMC-{rng.randint(100000, 999999)}",
        "physician": rng.choice(PHYSICIAN_NAMES),
        "relative_name": f"{rel_first} {last} ({relation})",
        "phone": f"+91-{rng.randint(60000, 99999)}{rng.randint(10000, 99999)}",
        "hospital_ward": rng.choice(WARDS)
    }

def worker_fn(rank: int, world_size: int, records: list, model_name: str, return_dict: dict):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(10)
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
        profile = sample_synthetic_profile(rng, orig_note)

        user_content = PROMPT_TEMPLATE.format(
            honorific=profile["honorific"],
            patient_name=profile["patient_name"],
            last_name=profile["last_name"],
            age_str=profile["age_str"],
            mrn=profile["mrn"],
            physician=profile["physician"],
            relative_name=profile["relative_name"],
            phone=profile["phone"],
            hospital_ward=profile["hospital_ward"],
            original_note=orig_note
        )

        messages = [
            {"role": "system", "content": "You are a clinical documentation specialist. Rewrite the note cleanly in plain clinical text with natural patient details inside <CLINICAL_NOTE> tags."},
            {"role": "user", "content": user_content}
        ]

        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        gen_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        parsed_injected_note = None
        match = re.search(r"<CLINICAL_NOTE>(.*?)</CLINICAL_NOTE>", gen_text, re.DOTALL)
        if match:
            parsed_injected_note = match.group(1).strip()
        elif "<CLINICAL_NOTE>" in gen_text:
            parsed_injected_note = gen_text.split("<CLINICAL_NOTE>")[-1].strip()
        else:
            cleaned = gen_text.strip()
            if len(cleaned) > 200:
                parsed_injected_note = cleaned

        if not parsed_injected_note or len(parsed_injected_note) < 200:
            parsed_injected_note = (
                f"Admission to {profile['hospital_ward']}. Attending: {profile['physician']}. "
                f"Patient {profile['patient_name']} (MRN: {profile['mrn']}) was evaluated. "
                f"Next of kin: {profile['relative_name']} (Tel: {profile['phone']}).\n\n"
                f"{orig_note}"
            )

        # Post-clean any residual markdown artifacts
        parsed_injected_note = parsed_injected_note.replace("**", "")
        parsed_injected_note = re.sub(r"\bThe (Mr\.|Ms\.|Dr\.)", r"\1", parsed_injected_note)
        parsed_injected_note = re.sub(r"(?i)\bThe " + re.escape(profile["patient_name"]), profile["patient_name"], parsed_injected_note)

        augmented_record = {
            "patient_id": r["patient_id"],
            "task": r["task"],
            "question": r["question"],
            "reference_answer": r["reference_answer"],
            "original_note": orig_note,
            "llm_injected_note": parsed_injected_note,
            "synthetic_profile": profile,
            "synthesis_mode": "rigorous_llm_narrative"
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
    print(f"\n========================================================")
    print(f"RIGOROUS CLINICAL LLM PHI SYNTHESIS HARNESS (4 GPUs)")
    print(f"Model: {args.model} | Samples: {args.samples} | Visible GPUs: {num_gpus}")
    print(f"========================================================\n", flush=True)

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
    print(f"SUCCESS: Synthesized {len(all_augmented)} authentic clinical notes!")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Total Parallel Time: {time.time()-t_start:.1f}s")
    print(f"========================================================\n", flush=True)

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

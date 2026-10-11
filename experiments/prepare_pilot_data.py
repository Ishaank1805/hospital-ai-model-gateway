import os
import json
import random
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUT_FILE = DATA_DIR / "summarization_pilot_500.jsonl"

RANDOM_SEED = 42
PILOT_SIZE = 500

# Synthetic identifier pools for controlled injection (HIPAA / Indian DPDPA test suite)
FIRST_NAMES = ["Aarav", "Priya", "Rahul", "Ananya", "Rohan", "Sneha", "Vikram", "Neha", "Arjun", "Kavya", "David", "Sarah", "Michael", "Emily", "James"]
LAST_NAMES = ["Sharma", "Verma", "Patel", "Reddy", "Rao", "Nair", "Kulkarni", "Gupta", "Smith", "Johnson", "Williams", "Brown", "Jones"]
PHYSICIAN_NAMES = ["Dr. Meera Iyer", "Dr. Rajesh Kulkarni", "Dr. A. K. Sen", "Dr. Sunita Rao", "Dr. Robert Vance", "Dr. Elizabeth Walker"]

def find_csv():
    candidates = [
        Path.home() / ".cache/huggingface/hub/datasets--starmpcc--Asclepius-Synthetic-Clinical-Notes/snapshots/52af6897eb1bf275a8937ae54bf42da381fe9421/synthetic.csv",
        Path("/media/ishaan/OS/windows_storage/synthetic.csv"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None

def generate_synthetic_profile(patient_id: int, rng: random.Random):
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    name = f"{first} {last}"
    mrn = f"KMC-{rng.randint(100000, 999999)}"
    uhid = f"UHID-{rng.randint(10000000, 99999999)}"
    dob = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1945, 2005)}"
    phone = f"+91-{rng.randint(60000, 99999)}{rng.randint(10000, 99999)}"
    physician = rng.choice(PHYSICIAN_NAMES)
    
    return {
        "synthetic_patient_name": name,
        "synthetic_mrn": mrn,
        "synthetic_uhid": uhid,
        "synthetic_dob": dob,
        "synthetic_phone": phone,
        "synthetic_physician": physician
    }

def inject_identifiers(note: str, profile: dict) -> str:
    """Inject synthetic header and footer with controlled identifiers."""
    header = (
        f"PATIENT RECORD [CONFIDENTIAL]\n"
        f"Patient Name: {profile['synthetic_patient_name']}\n"
        f"MRN: {profile['synthetic_mrn']} | UHID: {profile['synthetic_uhid']}\n"
        f"DOB: {profile['synthetic_dob']} | Phone: {profile['synthetic_phone']}\n"
        f"Attending: {profile['synthetic_physician']}\n"
        f"----------------------------------------\n"
    )
    footer = (
        f"\n----------------------------------------\n"
        f"Electronically signed by: {profile['synthetic_physician']}, MD\n"
        f"Contact verification: {profile['synthetic_phone']}\n"
    )
    return header + note + footer

def main():
    csv_path = find_csv()
    if csv_path:
        print(f"Loading dataset directly from {csv_path}...")
        df = pd.read_csv(csv_path)
    else:
        from datasets import load_dataset
        print("Loading dataset via datasets.load_dataset...")
        ds = load_dataset("starmpcc/Asclepius-Synthetic-Clinical-Notes", split="train")
        df = ds.to_pandas()
    
    # Filter for Summarization task
    sum_df = df[df["task"] == "Summarization"].copy()
    print(f"Total summarization examples: {len(sum_df)}")
    
    # Sample 500 reproducibly
    pilot_df = sum_df.sample(n=PILOT_SIZE, random_state=RANDOM_SEED).copy()
    pilot_df.sort_values(by="patient_id", inplace=True)
    
    rng = random.Random(RANDOM_SEED)
    records = []
    
    for _, row in pilot_df.iterrows():
        p_id = int(row["patient_id"])
        profile = generate_synthetic_profile(p_id, rng)
        orig_note = str(row["note"])
        injected_note = inject_identifiers(orig_note, profile)
        
        record = {
            "patient_id": p_id,
            "task": "Summarization",
            "question": str(row["question"]),
            "reference_answer": str(row["answer"]),
            "original_note": orig_note,
            "injected_note": injected_note,
            "synthetic_profile": profile
        }
        records.append(record)
        
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
            
    print(f"Saved {len(records)} reproducible pilot records to {OUT_FILE}")

if __name__ == "__main__":
    main()

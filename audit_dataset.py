import os
import json
from pathlib import Path
import pandas as pd
from datasets import load_dataset

# Ensure cache uses Windows storage
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = os.path.expanduser("~/windows storage/hf_cache")

OUT = Path("reports")
OUT.mkdir(exist_ok=True)
DATASET_ID = "starmpcc/Asclepius-Synthetic-Clinical-Notes"

print("Loading dataset...")
ds = load_dataset(DATASET_ID, split="train")
df = ds.to_pandas()

required = {"patient_id", "note", "question", "answer", "task"}
missing_columns = required - set(df.columns)
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("\n=== BASIC STATISTICS ===")
print("Total rows:", len(df))
print("Unique patient IDs:", df["patient_id"].nunique())
print("Duplicate rows:", int(df.duplicated().sum()))
print("Unique notes:", df["note"].nunique())
print("Duplicate notes:", int(df["note"].duplicated().sum()))

print("\n=== MISSING VALUES ===")
print(df[list(required)].isna().sum())

print("\n=== TASK DISTRIBUTION ===")
task_counts = df["task"].value_counts(dropna=False)
print(task_counts.to_string())
task_counts.to_csv(OUT / "task_distribution.csv")

print("\n=== TEXT LENGTHS (CHARACTERS) ===")
length_stats = {}
for col in ["note", "question", "answer"]:
    lengths = df[col].astype(str).str.len()
    length_stats[col] = {
        "mean": float(lengths.mean()),
        "std": float(lengths.std()),
        "min": int(lengths.min()),
        "median": float(lengths.median()),
        "max": int(lengths.max()),
        "p95": float(lengths.quantile(0.95))
    }
    print(f"\n{col.upper()} LENGTH STATS:")
    print(f"  Mean:   {lengths.mean():.1f}")
    print(f"  Std:    {lengths.std():.1f}")
    print(f"  Min:    {lengths.min()}")
    print(f"  Median: {lengths.median():.1f}")
    print(f"  Max:    {lengths.max()}")
    print(f"  p95:    {lengths.quantile(0.95):.1f}")

with open(OUT / "length_stats.json", "w") as f:
    json.dump(length_stats, f, indent=2)

print("\n=== PATIENT NOTE DISTRIBUTION ===")
notes_per_patient = df.groupby("patient_id")["note"].nunique()
tasks_per_patient = df.groupby("patient_id")["task"].count()
print(f"Notes per patient (mean/max): {notes_per_patient.mean():.2f} / {notes_per_patient.max()}")
print(f"Tasks per patient (mean/max): {tasks_per_patient.mean():.2f} / {tasks_per_patient.max()}")

print("\n=== SAMPLE TASK PER TASK TYPE ===")
for task_name in df["task"].unique():
    sample = df[df["task"] == task_name].iloc[0]
    print(f"\nTask: {task_name}")
    print(f"  Question: {sample['question'][:120]}...")
    print(f"  Answer:   {sample['answer'][:120]}...")

print("\nAudit completed! Reports saved to reports/")

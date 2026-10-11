import os
from pathlib import Path
import pandas as pd
from datasets import load_dataset

# Ensure cache uses Windows storage
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = os.path.expanduser("~/windows storage/hf_cache")

OUT = Path("reports")
OUT.mkdir(exist_ok=True)

print("Loading dataset...")
ds = load_dataset(
    "starmpcc/Asclepius-Synthetic-Clinical-Notes",
    split="train",
)
df = ds.to_pandas()

output_lines = []
def log(s=""):
    print(s)
    output_lines.append(str(s))

log("Total rows: " + str(len(df)))
log("Unique patient IDs: " + str(df["patient_id"].nunique()))
log("Duplicate full rows: " + str(df.duplicated().sum()))
log("Unique notes: " + str(df["note"].nunique()))
log("\nMissing values:")
log(df[["patient_id", "note", "question", "answer", "task"]].isna().sum().to_string())

log("\nTasks per patient:")
log(df.groupby("patient_id")["task"].nunique().value_counts().sort_index().to_string())

log("\nExample summarization records:")
sample_df = df.loc[df["task"] == "Summarization", ["patient_id", "question", "answer"]].head(3)
log(sample_df.to_string(index=False))

with open(OUT / "patient_overlap_report.txt", "w") as f:
    f.write("\n".join(output_lines))

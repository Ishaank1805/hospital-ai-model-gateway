"""Download the published v1.3 benchmark on Ada and audit its labels."""
import hashlib
import json
import sqlite3
import urllib.request
from collections import Counter
from pathlib import Path

REVISION = "911f34c4ac65a508543c4b3b90c373a0cd16534d"
URL = f"https://raw.githubusercontent.com/sparkcpark/synthetic_hospital/{REVISION}/benchmark_v1.3.db"
BYTES = 92430336
TABLES = ("benchmark_ground_truth", "encounter_ehr_sections", "relevance_judgments", "imaging_orders")


def database_path():
    root = Path.home() / "tah"
    if not Path.cwd().resolve().is_relative_to(root.resolve()):
        raise RuntimeError("Run the cohort audit on Ada under ~/tah")
    directory = root / "datasets" / "synthetic-hospital" / REVISION
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "benchmark_v1.3.db"
    if not path.exists():
        partial = path.with_suffix(".partial")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > BYTES:
            raise ValueError("Partial download exceeds the published file size")
        if offset < BYTES:
            request = urllib.request.Request(URL)
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status == 206:
                    expected = f"bytes {offset}-{BYTES - 1}/{BYTES}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError("Unexpected byte range for the published database")
                elif response.status == 200:
                    offset = 0
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                print(json.dumps({"download_resume_bytes": offset, "expected_bytes": BYTES}), flush=True)
                with partial.open("ab" if offset else "wb") as out:
                    while chunk := response.read(2**20):
                        out.write(chunk)
        if partial.stat().st_size != BYTES:
            raise ValueError("The published database download has an unexpected size")
        partial.replace(path)
    return path


def main():
    path = database_path()
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
        if digest is None:
            sha = hashlib.sha256()
            for chunk in iter(lambda: source.read(2**20), b""):
                sha.update(chunk)
            digest = sha.hexdigest()
    print(json.dumps({"revision": REVISION, "bytes": path.stat().st_size, "sha256": digest}), flush=True)
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        for table in TABLES:
            columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
            if not columns:
                raise ValueError(f"Missing published schema table {table}")
            print(json.dumps({"table": table, "columns": columns}), flush=True)
        rows = db.execute("SELECT task, split, patient_id, ground_truth FROM benchmark_ground_truth")
        counts = Counter()
        patients = {}
        structures = Counter()
        for task, split, patient, truth in rows:
            counts[task, split] += 1
            if patient:
                patients.setdefault(patient, set()).add(split)
            parsed = json.loads(truth)
            fields = ",".join(sorted(parsed)) if isinstance(parsed, dict) else type(parsed).__name__
            structures[task, fields] += 1
        if any(len(splits) > 1 for splits in patients.values()):
            raise ValueError("Published splits overlap by patient")
        for (task, split), count in sorted(counts.items()):
            print(json.dumps({"task": task, "split": split, "items": count}), flush=True)
        for (task, fields), count in sorted(structures.items()):
            print(json.dumps({"task": task, "reference_fields": fields, "items": count}), flush=True)


if __name__ == "__main__":
    main()

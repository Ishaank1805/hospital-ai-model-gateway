"""Reproduce upstream item IDs and measure eligibility without evaluating models."""
import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import upstream_sh_items as upstream


def main(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == upstream.DB_SHA256, digest
    expected = json.loads(Path("upstream_joins.json").read_text())
    rebuilt = {"13": upstream.complaints(path), "16": upstream.multi(path)}
    excluded = set()
    for study, items in rebuilt.items():
        keys = sorted(item["id"] for item in items)
        assert len(keys) == len(set(keys)) == expected[study]["items"]
        assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == expected[study]["sha256"]
        assert all(sum(option[3:] == item["correct"] for option in item["options"].splitlines()) == 1
                   for item in items)
        patients = {str(item["patient_id"]) for item in items}
        excluded.update(patients)
        print(json.dumps({"study": study, "joined_items": len(keys), "patients": len(patients)}))
    with gzip.open("cohort.jsonl.gz", "rt") as stream:
        excluded.update(str(json.loads(row)["patient_id"]) for row in stream)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as database:
        eligible = {}
        for split, pid in database.execute("""
            SELECT DISTINCT g.split, g.patient_id FROM benchmark_ground_truth AS g
            WHERE g.task='patient_diagnosis' AND g.patient_id IN (
                SELECT patient_id FROM longitudinal_encounters
                GROUP BY patient_id HAVING COUNT(DISTINCT encounter_date) >= 5
            )
        """):
            if str(pid) not in excluded:
                eligible.setdefault(split, set()).add(str(pid))
    print(json.dumps({"database_sha256": digest, "excluded_known_patients": len(excluded),
                      "remaining_after_known_exclusions_by_split": {k: len(v) for k,v in sorted(eligible.items())},
                      "scope": "Eligibility only. Additional prior-study exclusions and gold adjudication required."}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

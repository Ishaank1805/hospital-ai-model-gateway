"""Evaluate routing on a fixed shortlist of published chart relevance judgments."""
import hashlib
import json
import sqlite3
from pathlib import Path

from crossed_pilot import CANDIDATES, vocabulary
from evaluate_router import evaluate
from router_inference import infer

REVISION = "911f34c4ac65a508543c4b3b90c373a0cd16534d"
DIGEST = "8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb"
PREVIEW_WORDS = 12


def make_cases(db):
    diagnoses = dict(db.execute("SELECT diagnosis_id, display_name FROM diagnoses"))
    rows = db.execute("""
        SELECT gt_id, patient_id, split, ground_truth
        FROM benchmark_ground_truth
        WHERE task='evidence_retrieval' AND split IN ('train', 'public')
        ORDER BY gt_id
    """)
    for gt, patient, split, truth in rows:
        concepts = [diagnoses[item["diagnosis_id"]] for item in json.loads(truth)["query_diagnoses"]
                    if not item.get("excluded_nondiagnostic") and diagnoses.get(item["diagnosis_id"])]
        if not concepts:
            continue
        query = vocabulary(" ".join(concepts))
        candidates = []
        for section, encounter, kind, passage, grade in db.execute("""
            SELECT s.id, s.encounter_id, s.section_type, s.section_text, r.relevance_grade
            FROM relevance_judgments r
            JOIN encounter_ehr_sections s ON s.id = CAST(SUBSTR(r.passage_id, 5) AS INTEGER)
            WHERE r.gt_id = ? AND r.passage_source = 'encounter_section'
        """, (gt,)):
            words = passage.split()
            if len(words) >= 2 * PREVIEW_WORDS:
                base_overlap = len(query & vocabulary(" ".join(words[:PREVIEW_WORDS])))
                candidates.append((-base_overlap, section, encounter, kind, words, grade))
        top = sorted(candidates)[:len(CANDIDATES)]
        if len(top) != len(CANDIDATES):
            continue
        best = max(row[-1] for row in top)
        if best < 2 or all(row[-1] == best for row in top):
            continue
        good = [label for label, row in zip(CANDIDATES, top) if row[-1] == best]

        def render(length):
            return "\n".join(f"Section {label} ({row[3]}): {' '.join(row[4][:length])}"
                             for label, row in zip(CANDIDATES, top))

        yield {
            "id": str(gt), "patient": patient, "split": split,
            "question": "Which section provides the strongest chart evidence for the listed conditions? "
                        + "; ".join(concepts),
            "options": [f"Section {label}" for label in CANDIDATES],
            "gold": good[0], "gold_choices": good,
            "base": render(PREVIEW_WORDS), "expanded": render(2 * PREVIEW_WORDS),
            "base_words": len(CANDIDATES) * PREVIEW_WORDS,
            "features": {"retrieval_gap": top[1][0] - top[0][0],
                         "different_source": int(len({row[2] for row in top}) > 1)},
            "section_ids": [row[1] for row in top],
            "relevance_grades": [row[-1] for row in top],
        }


def main():
    path = Path.home() / "tah" / "datasets" / "synthetic-hospital" / REVISION / "benchmark_v1.3.db"
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError("Published Synthetic Hospital database checksum mismatch")
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        cases = list(make_cases(db))
    train = [case for case in cases if case["split"] == "train"]
    test = [case for case in cases if case["split"] == "public"]
    if not train or not test or {row["patient"] for row in train} & {row["patient"] for row in test}:
        raise ValueError("The official patient splits must be nonempty and disjoint")
    print(json.dumps({"task": "shortlist top-grade chart evidence selection",
                      "revision": REVISION, "train": len(train), "test": len(test),
                      "words_per_preview": PREVIEW_WORDS}), flush=True)
    infer(cases)
    fields = ("id", "patient", "split", "base_words", "features", "gold_choices",
              "predictions", "correct", "section_ids", "relevance_grades")
    with Path("synthetic-hospital-outcomes.jsonl").open("w", encoding="utf-8") as out:
        for case in cases:
            out.write(json.dumps({key: case[key] for key in fields}) + "\n")
    import evaluate_router
    from nonlinear_audit import nonlinear_fit
    evaluate_router.ridge_predictions = nonlinear_fit
    for result in evaluate(cases, splits=[(train, test)]):
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

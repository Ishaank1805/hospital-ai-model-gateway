"""Resolve fixed diagnosis disagreements locally from structured encounter views."""
import json
import re
from pathlib import Path

import numpy as np
import torch

from consult import Reader, load_cases, prior_rows
from date_replay import HEADER, SEPARATOR

NAME = re.compile(r"encounter where (.+?) was first documented", re.I)
COMPLAINT = re.compile(r"(?im)^CHIEF COMPLAINT:[ \t]*\n?([^\n]+)")
SECTIONS = re.compile(r"(?m)^([A-Z][A-Z /&_-]{2,48}):")


def structure(case, targeted):
    name = NAME.search(case["question"])
    assert name, case["id"]
    needle = re.compile(r"(?<!\w)" + re.escape(name[1]) + r"(?!\w)", re.I)
    notes = [(match[1], note) for note in case["documents"].split(SEPARATOR)
             if (match := HEADER.match(note))]
    blocks = []
    for day, note in sorted(notes, key=lambda entry: entry[0]):
        complaint = COMPLAINT.search(note)
        if not targeted:
            excerpt = note[HEADER.match(note).end():].strip()[:440]
        else:
            headings = list(SECTIONS.finditer(note))
            snippets = []
            end = 0
            for hit in needle.finditer(note):
                if hit.start() < end:
                    continue
                heading = next((h[1] for h in reversed(headings) if h.start() <= hit.start()), "UNLABELED")
                end = hit.end() + 85
                snippets.append(f"[{heading}] {' '.join(note[max(0, hit.start()-75):end].split())}")
            excerpt = "\n".join(snippets)[:440] or "(No exact target mention found.)"
        blocks.append(f"{day} | Complaint: {complaint[1].strip() if complaint else 'unavailable'}\n{excerpt}")
    return "\n\n".join(blocks)


def main():
    cases = load_cases()
    rows = prior_rows(cases)
    reader = Reader("edge")
    predictions = []
    for case, row in zip(cases, rows):
        if case["kind"] != "cc-dx" or not row["disagreement"]:
            continue
        record = {key: row[key] for key in ("gold", "local", "cloud_initial", "initial_advice",
                                             "longer_context_fallback")}
        for arm, targeted, cloud in (("generic_view", False, True),
                                     ("targeted_view", True, True),
                                     ("targeted_no_cloud", True, False)):
            advice = f"\nInitial compact cloud answer: {row['cloud_initial']}. Treat it as tentative." if cloud else ""
            packed = structure(case, targeted)
            record[arm] = reader.answer(f"{case['question']}\n{case['options']}\n"
                                        f"Local encounter evidence:\n{packed}{advice}\n"
                                        "Use the encounter notes to justify your choice internally. "
                                        "Answer with one option letter.")
        predictions.append(record)

    assert len(predictions) == 52
    Path("local-diagnosis.jsonl").write_text("".join(json.dumps(row) + "\n" for row in predictions))
    draws = np.random.default_rng(20261).integers(len(predictions), size=(10000, len(predictions)))
    for arm in predictions[0]:
        if arm == "gold":
            continue
        hit = np.array([r[arm] == r["gold"] for r in predictions], dtype=int)
        report = {"arm": arm, "n": len(hit), "accuracy": hit.mean()}
        for ref in ("cloud_initial", "generic_view", "longer_context_fallback"):
            delta = hit - np.array([r[ref] == r["gold"] for r in predictions], dtype=int)
            report[f"vs_{ref}"] = {"gain": delta.mean(), "rescues": int(sum(delta > 0)),
                                  "regressions": int(sum(delta < 0)),
                                  "paired_95ci": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
        print(json.dumps(report))


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

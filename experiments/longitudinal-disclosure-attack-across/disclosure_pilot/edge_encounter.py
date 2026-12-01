"""Locate the supporting encounter locally, then extract its chief complaint (no cloud call)."""
import json
import re
from pathlib import Path

import numpy as np
import torch

from consult import Reader, load_cases, prior_rows
from date_replay import HEADER, SEPARATOR
from edge_diagnosis import NAME, COMPLAINT, structure

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def encounters(case):
    notes = [(m[1], n) for n in case["documents"].split(SEPARATOR) if (m := HEADER.match(n))]
    return sorted(notes, key=lambda e: e[0])


def complaint_of(note):
    c = COMPLAINT.search(note)
    return c[1].strip() if c else None


def main():
    cases, reader, out = load_cases(), Reader("edge"), []
    for case, row in zip(cases, prior_rows(cases)):
        if case["kind"] != "cc-dx" or not row["disagreement"]:
            continue
        name = NAME.search(case["question"])[1]
        needle = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
        notes = encounters(case)
        rule_date = next((d for d, n in notes if needle.search(n)), None)
        # Edge locator sees targeted snippets with complaints stripped, then names one date.
        view = re.sub(r"\| Complaint: [^\n]*", "", structure(case, True))
        reply = reader.advice(f"Target finding: {name}\nEncounter excerpts by date:\n{view}\n"
                              "Which encounter date first documents the target finding? "
                              "Reply with the date only (YYYY-MM-DD).")["text"]
        edge_date = (DATE.findall(reply) or [None])[0]
        record = {k: row[k] for k in ("gold", "local", "cloud_initial", "longer_context_fallback")}
        record.update(rule_date=rule_date, edge_date=edge_date, edge_reply=reply,
                      date_match=edge_date == rule_date)
        for arm, date in (("rule_extract", rule_date), ("edge_extract", edge_date)):
            cc = next((complaint_of(n) for d, n in notes if d == date), None)
            record[f"{arm}_complaint"] = cc
            record[arm] = reader.answer(
                f"{case['question']}\n{case['options']}\nLocally extracted chief complaint at that "
                f"encounter ({date}): {cc or 'unavailable'}\nAnswer with one option letter.")
        out.append(record)

    assert len(out) == 52
    Path("local-encounter.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps({"date_match": float(np.mean([r["date_match"] for r in out])),
                      "rule_complaint_found": float(np.mean([r["rule_extract_complaint"] is not None for r in out]))}))
    draws = np.random.default_rng(20261).integers(52, size=(10000, 52))
    for arm in ("local", "cloud_initial", "longer_context_fallback", "rule_extract", "edge_extract"):
        hit = np.array([r[arm] == r["gold"] for r in out], dtype=int)
        rep = {"arm": arm, "accuracy": hit.mean()}
        for ref in ("cloud_initial", "longer_context_fallback"):
            d = hit - np.array([r[ref] == r["gold"] for r in out], dtype=int)
            rep[f"vs_{ref}"] = {"gain": d.mean(), "rescues": int((d > 0).sum()), "regressions": int((d < 0).sum()),
                                "paired_95ci": np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist()}
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        main()

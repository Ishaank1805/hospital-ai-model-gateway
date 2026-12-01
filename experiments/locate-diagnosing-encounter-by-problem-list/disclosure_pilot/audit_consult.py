"""Compare answer-bearing field availability on the fixed pilot disagreements."""
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from context_view import local_context

RUN = "c870f5de-8053-42ec-a649-2ee018b84522"
PREVIOUS = Path("/tmp/tah-consult-c870")
COMPLAINT = re.compile(r"(?im)^CHIEF COMPLAINT:[ \t]*\n?([^\n]+)")


def normalize(text):
    return " ".join(text.casefold().split())


def fields(text):
    return {normalize(match[1]) for match in COMPLAINT.finditer(text)}


with gzip.open("cohort.jsonl.gz", "rt") as stream:
    cases = [json.loads(line) for line in stream]
assert Path("cohort.jsonl.gz").read_bytes() == (PREVIOUS / "cohort.jsonl.gz").read_bytes()
rows = [json.loads(line) for line in (PREVIOUS / "consultation.jsonl").read_text().splitlines()]
assert len(cases) == len(rows) == 160
groups = defaultdict(list)
for case, row in zip(cases, rows):
    gold, = [option[0] for option in case["options"].splitlines() if option[3:] == case["correct"]]
    assert (row["kind"], row["gold"]) == (case["kind"], gold)
    assert row["disagreement"] == (row["local"] != row["cloud_initial"])
    if not row["disagreement"]:
        continue
    compact, wide = (local_context(case, cap).split("\nLocal chart excerpt:\n", 1)[1]
                     for cap in (2400, 6500))
    answer = normalize(case["correct"])
    status = ("compact_field_present" if answer in fields(compact) else
              "first_present_in_longer_view" if answer in fields(wide) else
              "field_missing_from_both")
    for kind in ("all", case["kind"]):
        groups[kind, status].append(row)

arms = ("local", "cloud_initial", "initial_advice", "grounded_targeted", "longer_context_fallback")
for (kind, status), subset in sorted(groups.items()):
    print(json.dumps({"kind": kind, "literal_evidence": status, "n": len(subset),
                      "correct": {a: sum(r[a] == r["gold"] for r in subset) for a in arms},
                      "wide_only_rescues": sum(r["longer_context_fallback"] == r["gold"]
                                               and r["grounded_targeted"] != r["gold"] for r in subset)}))

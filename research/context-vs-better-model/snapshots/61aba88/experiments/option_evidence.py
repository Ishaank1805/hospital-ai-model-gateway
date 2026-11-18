"""Replay frozen actions using answer-conditioned chart evidence features."""
import hashlib
import json
import urllib.request
from pathlib import Path

from crossed_pilot import CANDIDATES, vocabulary
from evaluate_router import evaluate
from longhealth_headroom import DIGEST, URL
from router_inference import make_cases

SOURCE_RUN = "0e4f2e72-c9fd-4c9c-984e-b0434da78454"
FIELDS = ("chosen_support_delta", "alternative_support_delta", "candidate_discrimination")


def evidence_features(case, chosen):
    option_words = [vocabulary(text) for text in case["options"]]
    shared = set.intersection(*option_words)
    option_words = [tokens - shared for tokens in option_words]
    base = vocabulary(case["base"])
    expansion = vocabulary(case["expanded"])
    gain = [len((expansion - base) & tokens) / max(1, len(tokens)) for tokens in option_words]
    index = CANDIDATES.index(chosen)
    rival = max(score for j, score in enumerate(gain) if j != index)
    return dict(zip(FIELDS, (gain[index], rival, rival - gain[index])))


def main():
    root = Path.home() / "tah" / "engine" / "runs"
    inputs = [path for path in root.rglob("routing-outcomes.jsonl") if SOURCE_RUN in path.parts]
    if len(inputs) != 1:
        raise ValueError(f"Expected one frozen outcome file for {SOURCE_RUN}, found {len(inputs)}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LongHealth benchmark checksum mismatch")
    cases = {case["id"]: case for case in make_cases(json.loads(data))}
    rows = [json.loads(line) for line in inputs[0].read_text().splitlines()]
    if len(rows) != len(cases) or {row["id"] for row in rows} != cases.keys():
        raise ValueError("Cached inference items do not match the pinned benchmark")
    if any(row["gold"] != cases[row["id"]]["gold"] for row in rows):
        raise ValueError("Cached inference labels do not match the pinned benchmark")
    for row in rows:
        row["features"].update(evidence_features(cases[row["id"]], row["predictions"]["accept"]))
    print(json.dumps({"source_run": SOURCE_RUN, "benchmark": DIGEST,
                      "study": "exploratory held-out replay with answer-option support"}), flush=True)
    for result in evaluate(rows, extra_fields=FIELDS):
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

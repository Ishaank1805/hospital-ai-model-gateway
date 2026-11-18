"""Fixed base excerpts with a source-linked contrast passage."""
import json
import re
from pathlib import Path

import router_inference as reader
from crossed_pilot import CANDIDATES, WIDTH, vocabulary

original_cases = reader.make_cases
SOURCE = "0e4f2e72-c9fd-4c9c-984e-b0434da78454"
CUES = {"no", "not", "denies", "denied", "discontinued", "stopped",
        "started", "previously", "current", "discharge", "admission", "later"}


def rank_passage(passage, question, chosen_words, rival_words):
    tokens = vocabulary(passage)
    query_support = len(tokens & vocabulary(question))
    chosen_support = len(tokens & chosen_words)
    rival_support = max(len(tokens & words) for words in rival_words)
    # Prefer evidence that can distinguish the chosen answer from a rival.
    contrast = rival_support - chosen_support
    cues = len(tokens & CUES) if (chosen_support or rival_support) else 0
    date = int(bool(re.search(r"\b(?:19|20)\d{2}\b", passage))) if cues else 0
    return (contrast, rival_support, query_support, cues + date)


def make_cases(benchmark):
    root = Path.home() / "tah/engine/runs"
    paths = [p for p in root.rglob("routing-outcomes.jsonl") if SOURCE in p.parts]
    if len(paths) != 1:
        raise ValueError("Expected one frozen base-answer file")
    answers = {row["id"]: row["predictions"]["accept"]
               for row in (json.loads(line) for line in paths[0].read_text().splitlines())}
    for case in original_cases(benchmark):
        selected = CANDIDATES.index(answers[case["id"]])
        options = [vocabulary(option) for option in case["options"]]
        common = set.intersection(*options)
        options = [words - common for words in options]
        rivals = [words for i, words in enumerate(options) if i != selected]
        candidates = []
        for source, text in sorted(benchmark[case["patient"]]["texts"].items()):
            words = text.split()
            for start in range(0, len(words) - WIDTH + 1, WIDTH):
                passage = " ".join(words[start:start + WIDTH])
                if passage in case["base"]:
                    continue
                score = rank_passage(passage, case["question"], options[selected], rivals)
                candidates.append((score, source, start, passage))
        if not candidates:
            raise ValueError("No non-overlapping passage")
        score, source, _, passage = max(candidates, key=lambda item: (item[0], item[1], item[2]))
        case["expanded"] = case["base"] + f"\n\n[{source}] {passage}"
        case["features"]["different_source"] = int(f"[{source}]" not in case["base"])
        # Original lexical gap belongs to the old ranking, so exclude it here.
        case["features"]["retrieval_gap"] = 0.0
        yield case


if __name__ == "__main__":
    reader.make_cases = make_cases
    reader.main()

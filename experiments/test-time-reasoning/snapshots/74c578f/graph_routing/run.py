"""Fit compact routing probes to completed Ada inference runs."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "tah"
TRAIN = "abe78fa2-9586-4c35-a8c8-793e2f925245"
TEST = "c1ab926d-155b-4c21-be0f-4b2870850ce3"


def load(run, size):
    directory = ROOT / "engine" / "runs" / run
    path, = directory.rglob("test-time-screen.jsonl")
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != size or len({row["id"] for row in rows}) != size:
        raise ValueError("Unexpected replay cohort")
    print(json.dumps({"run": run, "sha256": hashlib.sha256(raw).hexdigest(), "items": size}), flush=True)
    return rows


def main():
    if not Path.cwd().resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError("Expected Ada project directory")
    if "--worker" not in sys.argv:
        subprocess.run([str(ROOT / ".venv-crossed/bin/python"), "-B", __file__, "--worker"], check=True)
        return
    import numpy as np

    discovery, confirmation = load(TRAIN, 80), load(TEST, 240)
    rows = discovery + confirmation
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Overlapping replay cohorts")
    metadata = {}
    for path in sorted((ROOT / "datasets/medmcqa").glob("validation-*.json")):
        for entry in json.loads(path.read_bytes())["rows"]:
            row = entry["row"]
            metadata[row["id"]] = row
    n = len(discovery)
    subjects = sorted({(metadata[row["id"]]["subject_name"] or "") for row in discovery})
    scalar = []
    lexical = np.zeros((len(rows), 512))
    for i, row in enumerate(rows):
        question = metadata[row["id"]]
        words = re.findall(r"[a-z]+", question["question"].lower())
        options = [len(question["op" + letter].split()) for letter in "abcd"]
        scalar.append([row["margin"], np.log1p(len(words)), np.mean(options), max(options),
                       *[int((question["subject_name"] or "") == subject) for subject in subjects]])
        for word in set(words):
            digest = hashlib.blake2s(word.encode(), digest_size=4).digest()
            lexical[i, int.from_bytes(digest, "little") % lexical.shape[1]] = 1
    scalar = np.array(scalar)
    baseline = np.array([row["correct"]["direct"] for row in rows], dtype=int)
    rationale = np.array([row["correct"]["rationale"] for row in rows], dtype=int)
    signed = rationale - baseline

    def ridge(features):
        train = features[:n]
        scaled = (features - train.mean(0)) / np.maximum(train.std(0), .1)
        train = scaled[:n]
        width = train.shape[1]
        weights = np.linalg.solve(train @ train.T / width + np.eye(n),
                                  signed[:n] - signed[:n].mean())
        return (scaled[n:] @ train.T / width) @ weights

    scores = {"confidence": -scalar[n:, 0], "random": np.random.default_rng(391).random(len(confirmation)),
              "learned_margin": ridge(scalar[:, :1]), "metadata": ridge(scalar),
              "lexical": ridge(lexical), "combined": (ridge(scalar) + ridge(lexical)) / 2,
              "oracle": signed[n:]}
    predictions = {"direct": baseline[n:]}
    for arm, score in scores.items():
        chosen = np.argsort(-score, kind="stable")[:60]
        answers = baseline[n:].copy()
        answers[chosen] = rationale[n:][chosen]
        predictions[arm] = answers
    for arm, answers in predictions.items():
        comparisons = {}
        for reference in ("direct", "confidence", "random"):
            delta = answers - predictions[reference]
            rng = np.random.default_rng(762)
            ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(1), [.025, .975])
            comparisons[reference] = {"gain": float(delta.mean()), "paired_95ci": ci.tolist()}
        print(json.dumps({"arm": arm, "accuracy": float(answers.mean()), "quota": 0 if arm == "direct" else 60,
                          "comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    main()

"""Fixed nonlinear feature replay on existing official train/test outcomes."""
import json
from pathlib import Path

import numpy as np
import evaluate_router as router

SOURCE = "044c88fb-a78b-479d-a793-fc8e27943275"
linear_fit = router.ridge_predictions


def nonlinear_fit(train, targets, test):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    def expand(x):
        z = np.clip((x - mean) / scale, -5, 5)
        products = [z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i, z.shape[1])]
        return np.column_stack([z, *products])
    return linear_fit(expand(train), targets, expand(test))


def main():
    root = Path.home() / "tah/engine/runs"
    paths = [p for p in root.rglob("synthetic-hospital-outcomes.jsonl") if SOURCE in p.parts]
    if len(paths) != 1:
        raise ValueError("Expected exactly one frozen source outcome file")
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "heldout"]
    assert train and test
    assert not {r["patient"] for r in train} & {r["patient"] for r in test}
    print(json.dumps({"source": SOURCE, "train": len(train), "test": len(test),
                      "feature_map": "fixed degree-two with training standardized clipping at five"}), flush=True)
    router.ridge_predictions = nonlinear_fit
    for result in router.evaluate(rows, splits=[(train, test)]):
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

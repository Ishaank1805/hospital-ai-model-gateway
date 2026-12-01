"""Pilot of generated graph structure, graph execution and node routing."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "tah"


def main():
    if not Path.cwd().resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError("This run must stay under ~/tah")
    if "--worker" not in sys.argv:
        env = os.environ | {"HF_HOME": str(ROOT/"hf"), "XDG_CACHE_HOME": str(ROOT/"cache"),
                            "TMPDIR": str(ROOT/"tmp"), "HF_HUB_OFFLINE": "1",
                            "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([str(ROOT/".venv-crossed/bin/python"), __file__, "--worker"], env=env, check=True)
        return
    import hashlib
    import re
    import time
    import urllib.request
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import numpy as np
    from collections import Counter

    endpoint = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/"
    pubdir = ROOT / "datasets/pubmedqa"
    pubdir.mkdir(parents=True, exist_ok=True)

    def download(filename, expected=None):
        target = pubdir / filename
        if target.is_file():
            raw = target.read_bytes()
        else:
            with urllib.request.urlopen(endpoint + filename, timeout=45) as response:
                raw = response.read(4_000_001)
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) > 4_000_000 or (expected and digest != expected):
            raise ValueError(f"Unexpected dataset bytes for {filename}")
        records = json.loads(raw)
        if not target.exists():
            target.write_bytes(raw)
        return records, digest

    records, corpus_hash = download(
        "ori_pqal.json", "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d")
    official, split_hash = download("test_ground_truth.json")
    if len(official) != 500 or any(records[key]["final_decision"] != gold for key, gold in official.items()):
        raise ValueError("PubMedQA test split does not match the expected 500 labels")
    print(json.dumps({"pubmedqa_sha256": corpus_hash, "split_sha256": split_hash,
                      "items": len(official), "gpu": torch.cuda.get_device_name()}), flush=True)
    classes = ("yes", "no", "maybe")
    development = sorted(set(records) - set(official))
    selected = development + list(official)
    y = np.array([classes.index(records[key]["final_decision"]) for key in selected])
    n_dev = len(development)
    dev_order = np.random.default_rng(554).permutation(n_dev)
    calibration, router_train = dev_order[:250], dev_order[250:]
    gold = y[n_dev:]
    candidates = {}
    for size in ("1.5B", "3B"):
        name = f"Qwen/Qwen2.5-{size}-Instruct"
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
        tokens = [tok.encode(" " + label, add_special_tokens=False) for label in classes]
        if any(len(ids) != 1 for ids in tokens):
            raise ValueError("Expected single-token labels")
        label_ids = [ids[0] for ids in tokens]
        logits, features = [], []
        with torch.inference_mode():
            for count, key in enumerate(selected, 1):
                row = records[key]
                task = "Abstract:\n" + "\n".join(row["CONTEXTS"]) + "\nQuestion: " + row["QUESTION"]
                task += "\nAnswer with exactly one word: yes, no, or maybe."
                chat = tok.apply_chat_template([{"role": "user", "content": task}],
                                               tokenize=False, add_generation_prompt=True)
                inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
                hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
                logits.append(model.lm_head(hidden)[label_ids].float().cpu().numpy())
                features.append(hidden.float().cpu().numpy())
                if count % 250 == 0:
                    print(json.dumps({"model": size, "evaluated": count}), flush=True)
        del model
        torch.cuda.empty_cache()

        logits = np.array(logits, dtype=np.float64)
        features = np.array(features, dtype=np.float64)
        def probabilities(values):
            weights = np.exp(values - values.max(axis=1, keepdims=True))
            return weights / weights.sum(axis=1, keepdims=True)

        if size == "1.5B":
            candidates["small"] = logits
            continue

        target = np.eye(len(classes))[y[calibration]]
        bias = np.zeros(len(classes))
        for _ in range(150):
            error = target - probabilities(logits[calibration] + bias)
            bias += .25 * (error.mean(axis=0) - .05 * bias)
        calibrated = probabilities(logits + bias)
        x = (features - features[calibration].mean(axis=0)) / np.maximum(
            features[calibration].std(axis=0), .01)
        design = x[calibration]
        gram = design @ design.T / design.shape[1]
        kernel = x @ design.T / design.shape[1]
        candidates["adapted_large"] = calibrated + kernel @ np.linalg.solve(
            gram + np.eye(len(calibration)), target - calibrated[calibration])

    prior = np.bincount(y[calibration], minlength=3) / len(calibration)

    def recall(predictions, labels):
        return np.array([np.mean(predictions[labels == c] == c) for c in range(3)])

    def balance(values):
        strengths = (0., .5, 1., 1.5, 2., 3.)
        return max((values - strength * np.log(prior) for strength in strengths),
                   key=lambda scores: recall(scores[calibration].argmax(1), y[calibration]).mean())

    raw = candidates["small"]
    balanced = balance(raw)
    small = balanced.argmax(1)
    large = balance(np.log(np.maximum(candidates["adapted_large"], 1e-6))).argmax(1)
    utility = ((large == y).astype(int) - (small == y).astype(int)) / (3 * prior[y])
    margin = np.diff(np.sort(balanced, axis=1)[:, -2:], axis=1).ravel()
    features = np.column_stack((raw, np.eye(3)[small], margin))
    train = features[router_train]
    scaled = (features - train.mean(0)) / np.maximum(train.std(0), .01)
    design = scaled[router_train]
    gram = design @ design.T / design.shape[1]
    kernel = scaled[n_dev:] @ design.T / design.shape[1]
    target = utility[router_train]
    learned = kernel @ np.linalg.solve(gram + np.eye(len(design)), target - target.mean())
    quota = len(gold) // 4
    base, upgrade = small[n_dev:], large[n_dev:]
    predictions = {"raw_small": (raw[n_dev:].argmax(1), 0),
                   "balanced_small": (base, 0), "balanced_large": (upgrade, len(gold))}
    for name, score in {"confidence": -margin[n_dev:],
                        "random": np.random.default_rng(321).random(len(gold)),
                        "weighted_signed": learned, "weighted_oracle": utility[n_dev:]}.items():
        chosen = np.argsort(-score, kind="stable")[:quota]
        result = base.copy()
        result[chosen] = upgrade[chosen]
        predictions[name] = result, len(chosen)
    print(json.dumps({"items": len(gold), "readout_training": len(calibration),
                      "router_training": len(router_train), "class_counts": np.bincount(gold).tolist()}), flush=True)
    for name, (predicted, count) in predictions.items():
        correct = predicted == gold
        delta = correct.astype(int) - (base == gold).astype(int)
        rng = np.random.default_rng(762)
        by_class = [rng.choice(delta[gold == c], size=(4000, int((gold == c).sum()))).mean(1)
                    for c in range(3)]
        per_class = recall(predicted, gold)
        print(json.dumps({"policy": name, "accuracy": float(correct.mean()), "upgrades": count,
                          "macro_recall": float(per_class.mean()), "recall": dict(zip(classes, per_class)),
                          "macro_gain_vs_balanced_small": float(per_class.mean() - recall(base, gold).mean()),
                          "paired_95ci": np.quantile(np.mean(by_class, axis=0), [.025, .975]).tolist()}), flush=True)


if __name__ == "__main__":
    main()

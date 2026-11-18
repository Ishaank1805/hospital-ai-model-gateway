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
    gold = y[n_dev:]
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
        frozen = logits[n_dev:].argmax(axis=1) == gold

        def probabilities(values):
            weights = np.exp(values - values.max(axis=1, keepdims=True))
            return weights / weights.sum(axis=1, keepdims=True)

        def report(name, budget, values, baselines):
            predicted = values.argmax(axis=1)
            correct = predicted == gold
            comparisons = {}
            for baseline, reference in baselines.items():
                delta = correct.astype(int) - reference
                rng = np.random.default_rng(762)
                ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
                comparisons[baseline] = {"gain": float(delta.mean()), "paired_95ci": ci.tolist()}
            print(json.dumps({"model": size, "readout": name, "training_labels": budget,
                              "accuracy": float(correct.mean()),
                              "macro_recall": float(np.mean([correct[gold == i].mean()
                                                             for i in range(len(classes))])),
                              "predicted_counts": np.bincount(predicted, minlength=3).tolist(),
                              "comparisons": comparisons}), flush=True)
            return correct

        report("frozen", 0, logits[n_dev:], {})
        for budget in (16, 64, 256):
            train = dev_order[:budget]
            target = np.eye(len(classes))[y[train]]
            bias = np.zeros(len(classes))
            for _ in range(150):
                error = target - probabilities(logits[train] + bias)
                bias += .25 * (error.mean(axis=0) - .05 * bias)
            calibrated = probabilities(logits + bias)
            bias_only = report("class_bias", budget, calibrated[n_dev:], {"frozen": frozen})
            x = (features - features[train].mean(axis=0)) / np.maximum(features[train].std(axis=0), .01)
            design = x[train]
            gram = design @ design.T / design.shape[1]
            kernel = x[n_dev:] @ design.T / design.shape[1]
            inverse = gram + np.eye(budget)
            estimates = calibrated[n_dev:] + kernel @ np.linalg.solve(inverse, target - calibrated[train])
            report("feature_residual", budget, estimates, {"frozen": frozen, "class_bias": bias_only})


if __name__ == "__main__":
    main()

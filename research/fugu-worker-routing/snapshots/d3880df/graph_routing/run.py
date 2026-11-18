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
    predictions = {}
    costs = {}
    for size in ("1.5B", "3B"):
        name = f"Qwen/Qwen2.5-{size}-Instruct"
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")

        def label_ids(labels):
            encoded = [tok.encode(" " + label, add_special_tokens=False) for label in labels]
            if any(len(ids) != 1 for ids in encoded):
                raise ValueError("Expected single-token labels")
            return [ids[0] for ids in encoded]

        letters, words = label_ids("ABC"), label_ids(classes)
        def scores(prompt, ids):
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, ids]
            return logits.float().cpu().numpy()

        arms = {key: [] for key in ("letters", "rotated_once", "letter_average", "literal")}
        orders = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        start = time.perf_counter()
        with torch.inference_mode():
            for index, key in enumerate(official, 1):
                item = records[key]
                task = "Abstract:\n" + "\n".join(item["CONTEXTS"]) + "\nQuestion: " + item["QUESTION"]
                aligned = []
                for order in orders:
                    options = "\n".join(f"{letter}: {classes[i]}" for letter, i in zip("ABC", order))
                    logits = scores(task + "\n" + options + "\nChoose the correct option A-C.", letters)
                    aligned.append(logits[[order.index(i) for i in range(3)]])
                arms["letters"].append(classes[int(aligned[0].argmax())])
                arms["rotated_once"].append(classes[int(aligned[1].argmax())])
                arms["letter_average"].append(classes[int(np.mean(aligned, axis=0).argmax())])
                literal = scores(task + "\nAnswer with exactly one word: yes, no, or maybe.", words)
                arms["literal"].append(classes[int(literal.argmax())])
                if index % 100 == 0:
                    print(json.dumps({"model": size, "evaluated": index}), flush=True)
        predictions[size] = arms
        costs[size] = time.perf_counter() - start
        del model
        torch.cuda.empty_cache()

    gold = np.array(list(official.values()))
    with Path("pubmedqa-encoding.jsonl").open("w") as out:
        for index, (key, label) in enumerate(official.items()):
            out.write(json.dumps({"pmid": key, "gold": label, "predictions": {
                model: {arm: values[index] for arm, values in arms.items()}
                for model, arms in predictions.items()}}) + "\n")

    for size, arms in predictions.items():
        for arm, values in arms.items():
            correct = np.array(values) == gold
            print(json.dumps({"model": size, "arm": arm, "accuracy": float(correct.mean()),
                              "predicted_counts": Counter(values),
                              "per_label_accuracy": {label: float(correct[gold == label].mean())
                                                     for label in classes},
                              "aggregate_model_seconds": costs[size]}), flush=True)
    for arm in predictions["1.5B"]:
        first = (np.array(predictions["1.5B"][arm]) == gold).astype(int)
        second = (np.array(predictions["3B"][arm]) == gold).astype(int)
        delta = second - first
        rng = np.random.default_rng(762)
        ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"arm": arm, "gain_of_3b_vs_1_5b": float(delta.mean()),
                          "paired_95ci": ci.tolist()}), flush=True)


if __name__ == "__main__":
    main()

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

    directory = ROOT/"datasets/medqa"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/"test-0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18.jsonl"
    if not path.exists():
        url = "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18/phrases_no_exclude_test.jsonl"
        with urllib.request.urlopen(url, timeout=90) as response:
            data=response.read(10*1024*1024+1)
        if len(data)>10*1024*1024:
            raise ValueError("Dataset exceeds download size cap")
        path.write_bytes(data)
    data=[json.loads(line) for line in path.read_text().splitlines()]
    import random
    import numpy as np
    from collections import Counter

    remaining = list(range(len(data)))
    excluded = set(random.Random(20261118).sample(remaining, 100))
    for seed, count in ((20261119, 40), (20261120, 80)):
        excluded.update(random.Random(seed).sample([i for i in remaining if i not in excluded], count))
    screen = random.Random(20261121).sample([i for i in remaining if i not in excluded], 320)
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
    # Keep the answer label set fixed across test cases and omit the abstract conclusion.
    for key, gold in official.items():
        item = records[key]
        data.append({"question": "Abstract:\n" + "\n".join(item["CONTEXTS"])
                                 + "\nQuestion: " + item["QUESTION"],
                     "options": dict(zip("ABC", ("yes", "no", "maybe"))), "answer": gold})
    selected = screen[:200] + list(range(len(data) - len(official), len(data)))
    print(json.dumps({"medqa_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "pubmedqa_sha256": corpus_hash, "pubmedqa_split_sha256": split_hash,
                      "train": selected[:200], "test_pmids": sorted(official),
                      "gpu": torch.cuda.get_device_name()}), flush=True)
    results = {}
    for name in ("1.5B", "3B"):
        ident = "Qwen/Qwen2.5-" + name + "-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(ident, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            ident, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
        labels = [tokenizer.encode(" " + label, add_special_tokens=False) for label in "ABCD"]
        if any(len(label) != 1 for label in labels):
            raise ValueError("Expected single token labels")
        label_ids = [label[0] for label in labels]
        output = []
        with torch.inference_mode():
            for index in selected:
                row = data[index]
                gold, = [key for key, value in row["options"].items() if value == row["answer"]]
                predictions, margins = [], []
                choices = "ABCD" if "D" in row["options"] else "ABC"
                for order in (choices,):
                    prompt = row["question"] + "\n" + "\n".join(
                        f"{label}: {row['options'][original]}" for label, original in zip(choices, order)
                    ) + f"\nChoose the correct option A-{choices[-1]}."
                    chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                         tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(chat + "Answer:", return_tensors="pt").to("cuda")
                    hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
                    logits = model.lm_head(hidden)[label_ids[:len(choices)]].float()
                    top = logits.topk(2)
                    predictions.append(order[int(top.indices[0])])
                    margins.append(float(top.values[0] - top.values[1]))
                    if len(predictions) == 1:
                        latent = hidden.float().cpu().numpy()
                votes = Counter(predictions)
                voted = max(predictions, key=votes.get)
                output.append({"correct": predictions[0] == gold, "voted_correct": voted == gold,
                               "margin": margins[0],
                               "stability": [len(votes), max(votes.values()), votes[predictions[0]],
                                             float(np.mean(margins)), min(margins)],
                               "latent": latent})
                if len(output) % 80 == 0:
                    print(json.dumps({"model": name, "evaluated": len(output)}), flush=True)
        results[name] = output
        del model
        torch.cuda.empty_cache()

    small, strong = results["1.5B"], results["3B"]
    first = np.array([r["correct"] for r in small], dtype=int)
    upgraded = np.array([r["correct"] for r in strong], dtype=int)
    margin = np.array([r["margin"] for r in small])
    lexical = np.zeros((len(selected), 1024))
    for row, index in enumerate(selected):
        for token in set(re.findall(r"[a-z]+", data[index]["question"].lower())):
            key = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
            lexical[row, key % lexical.shape[1]] += 1
    latent = np.array([r["latent"] for r in small], dtype=np.float64)
    train, test = slice(0, 200), slice(200, None)

    def ridge(features):
        centered = features - features[train].mean(axis=0)
        scaled = centered / np.maximum(features[train].std(axis=0), 1e-5)
        x, y = scaled[train], (upgraded - first)[train]
        kernel = x @ x.T / x.shape[1]
        return (scaled[test] @ x.T / x.shape[1]) @ np.linalg.solve(
            kernel + np.eye(len(x)), y - y.mean())

    scores = {
        "confidence": -margin[test],
        "random": np.random.default_rng(318).random(len(first[test])),
        "learned_margin": ridge(margin[:, None]),
        "latent": ridge(latent),
        "lexical": ridge(lexical),
        "oracle": (upgraded - first)[test],
    }
    baseline = first[test]
    quota = len(baseline) // 4
    predictions = {}
    for name, score in scores.items():
        chosen = np.argsort(-score, kind="stable")[:quota]
        answers = baseline.copy()
        answers[chosen] = upgraded[test][chosen]
        predictions[name] = answers
    print(json.dumps({"small_accuracy": float(baseline.mean()), "strong_accuracy": float(upgraded[test].mean()),
                      "upgrades_per_policy": quota}), flush=True)
    for name, answers in predictions.items():
        delta = answers - predictions["confidence"]
        rng = np.random.default_rng(762)
        ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"policy": name, "accuracy": float(answers.mean()),
                          "gain_vs_confidence": float(delta.mean()), "paired_95ci": ci.tolist(),
                          "small_calls_per_item": 1}), flush=True)


if __name__ == "__main__":
    main()

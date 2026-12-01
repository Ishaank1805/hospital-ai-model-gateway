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
    excluded.update(screen)
    excluded.update(random.Random(20261122).sample([i for i in remaining if i not in excluded], 500))
    selected = [i for i in remaining if i not in excluded]
    print(json.dumps({"dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "test": selected, "gpu": torch.cuda.get_device_name()}), flush=True)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
    labels = [tok.encode(" " + letter, add_special_tokens=False) for letter in "ABCD"]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Expected single token labels")
    label_ids = [ids[0] for ids in labels]

    def score(question, options):
        prompt = question + "\n" + "\n".join(
            f"{label}: {value}" for label, value in zip("ABCD", options)
        ) + "\nChoose the correct option A-D."
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, label_ids]
        return logits.float().cpu().numpy()

    orders = ("ABCD", "BDAC", "CADB", "DCBA")
    rows = []
    with torch.inference_mode(), Path("position-pilot.jsonl").open("w") as out:
        null_bias = score("N/A", ["N/A"] * 4)
        print(json.dumps({"null_logits": null_bias.tolist()}), flush=True)
        for index in selected:
            row = data[index]
            gold, = [key for key, value in row["options"].items() if value == row["answer"]]
            scores = []
            for order in orders:
                logits = score(row["question"], [row["options"][letter] for letter in order])
                scores.append(logits[[order.index(letter) for letter in "ABCD"]])
            first = scores[0]
            predictions = [int(np.argmax(logits)) for logits in scores]
            votes = Counter(predictions)
            ranked = np.sort(first)
            correct = {
                "plain": "ABCD"[predictions[0]] == gold,
                "null_calibrated": "ABCD"[int(np.argmax(first - null_bias))] == gold,
                "vote": "ABCD"[max(predictions, key=votes.get)] == gold,
                "logit_average": "ABCD"[int(np.argmax(np.mean(scores, axis=0)))] == gold,
            }
            record = {"item": index, "margin": float(ranked[-1] - ranked[-2]), "correct": correct}
            rows.append(record)
            out.write(json.dumps(record) + "\n")
            if len(rows) % 50 == 0:
                print(json.dumps({"evaluated": len(rows)}), flush=True)
    plain = np.array([r["correct"]["plain"] for r in rows], dtype=int)
    averaged = np.array([r["correct"]["logit_average"] for r in rows], dtype=int)
    quota = len(rows) // 4
    margin = np.array([row["margin"] for row in rows])
    policies = {key: np.array([r["correct"][key] for r in rows], dtype=int)
                for key in rows[0]["correct"]}
    for key, score_values in {
        "gated_average": margin,
        "random_average": np.random.default_rng(318).random(len(rows)),
        "oracle_average": plain - averaged,
    }.items():
        chosen = np.argsort(score_values, kind="stable")[:quota]
        answers = plain.copy()
        answers[chosen] = averaged[chosen]
        policies[key] = answers

    print(json.dumps({"items": len(rows), "ensemble_replay_quota": quota}), flush=True)
    for name, answers in policies.items():
        baseline = policies["random_average"] if name == "gated_average" else plain
        delta = answers - baseline
        rng = np.random.default_rng(762)
        ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"policy": name, "accuracy": float(answers.mean()),
                          "baseline": "random_average" if name == "gated_average" else "plain",
                          "gain": float(delta.mean()), "paired_95ci": ci.tolist()}), flush=True)


if __name__ == "__main__":
    main()

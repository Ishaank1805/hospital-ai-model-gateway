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
    import math
    import statistics
    from collections import Counter

    indices = list(range(len(data)))
    excluded = set(random.Random(20261118).sample(indices, 100))
    for seed, count in ((20261119, 40), (20261120, 80)):
        excluded.update(random.Random(seed).sample([i for i in indices if i not in excluded], count))
    selected = random.Random(20261121).sample([i for i in indices if i not in excluded], 320)
    pool, test = selected[:200], selected[200:]
    print(json.dumps({"dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "pool": pool, "test": test, "gpu": torch.cuda.get_device_name()}), flush=True)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
    label_ids = [tok.encode(" " + label, add_special_tokens=False) for label in "ABCD"]
    if any(len(ids) != 1 for ids in label_ids):
        raise ValueError("Expected single token labels")
    label_ids = [ids[0] for ids in label_ids]

    def words(text):
        return set(re.findall(r"[a-z]+", text.lower()))

    stems = {i: words(data[i]["question"]) for i in selected}
    options = {i: words(" ".join(data[i]["options"].values())) for i in selected}
    frequency = Counter(word for i in pool for word in stems[i] | options[i])

    def similarity(query, document):
        overlap = sum(math.log1p(len(pool) / (1 + frequency[word])) for word in sorted(query & document))
        return overlap / math.sqrt(max(1, len(document)))

    def format_question(i):
        row = data[i]
        return row["question"] + "\n" + "\n".join(
            f"{letter}: {row['options'][letter]}" for letter in "ABCD")

    def answer(i):
        return next(letter for letter in "ABCD" if data[i]["options"][letter] == data[i]["answer"])

    rows = []
    with torch.inference_mode(), Path("retrieval-pilot.jsonl").open("w") as out:
        for i in test:
            lexical = sorted(pool, key=lambda j: similarity(stems[i], stems[j]), reverse=True)[:2]
            contrast = sorted(pool, key=lambda j: similarity(stems[i], stems[j]) +
                              similarity(options[i], options[j]), reverse=True)[:2]
            arms = {"plain": [], "random": random.Random(8129 + i).sample(pool, 2),
                    "lexical": lexical, "option_aware": contrast}
            results = {}
            for arm, demos in arms.items():
                prompt = "\n\n".join([format_question(j) + "\nCorrect answer: " + answer(j) for j in demos]
                                      + [format_question(i) + "\nChoose the correct option A-D."])
                chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                               tokenize=False, add_generation_prompt=True)
                inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
                start = time.perf_counter()
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, label_ids]
                prediction = "ABCD"[int(logits.argmax())]
                results[arm] = {"correct": prediction == answer(i), "tokens": inputs.input_ids.shape[1],
                                "seconds": time.perf_counter() - start, "demonstrations": demos}
            rows.append(results)
            out.write(json.dumps({"item": i, "results": results}) + "\n")
            out.flush()
            if len(rows) % 30 == 0:
                print(json.dumps({"evaluated": len(rows)}), flush=True)
    for arm in rows[0]:
        print(json.dumps({"arm": arm, "accuracy": statistics.mean(row[arm]["correct"] for row in rows),
                          "mean_input_tokens": statistics.mean(row[arm]["tokens"] for row in rows),
                          "mean_model_seconds": statistics.mean(row[arm]["seconds"] for row in rows)}), flush=True)
    for arm, baseline in (("lexical", "random"), ("option_aware", "random"),
                          ("option_aware", "lexical"), ("option_aware", "plain"), ("lexical", "plain")):
        delta = [int(row[arm]["correct"]) - int(row[baseline]["correct"]) for row in rows]
        rng = random.Random(762)
        draws = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(4000))
        print(json.dumps({"arm": arm, "baseline": baseline, "gain": statistics.mean(delta),
                          "paired_95ci": [draws[100], draws[3899]]}), flush=True)


if __name__ == "__main__":
    main()

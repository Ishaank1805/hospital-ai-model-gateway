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
    pilot = set(random.Random(20261118).sample(range(len(data)), 100))
    development = set(random.Random(20261119).sample(
        [index for index in range(len(data)) if index not in pilot], 40))
    selected = sorted(random.Random(20261120).sample(
        [index for index in range(len(data)) if index not in pilot | development], 80))
    cases=[]
    for i in selected:
        r=data[i]
        q={"No":i,"question":r["question"],"correct":r["answer"]}
        q.update({"answer_"+letter.lower():r["options"][letter] for letter in "ABCD"})
        cases.append((f"medqa_{i}", {"texts":{}}, q))
    print(json.dumps({"dataset_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                      "selected_indices":selected,"cohort":"MedQA four-option mirror"}),flush=True)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "free_disk": __import__("shutil").disk_usage(ROOT).free,
                      "study": "80 disjoint MedQA verification items"}), flush=True)
    models = {}
    def load(name):
        for key, (_, other) in models.items():
            if key != name:
                other.to("cpu")
        torch.cuda.empty_cache()
        if name not in models:
            for _, model in models.values():
                model.to("cpu")
            torch.cuda.empty_cache()
            ident = "Qwen/Qwen2.5-" + name + "-Instruct"
            tok = AutoTokenizer.from_pretrained(ident, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(ident, local_files_only=True,
                                                         torch_dtype=torch.float16).eval()
            models[name] = tok, model
        tok, model = models[name]
        model.to("cuda")
        return tok, model

    def call(name, prompt, limit):
        call_start = time.perf_counter()
        tok, model = load(name)
        text = tok.apply_chat_template([{"role":"user", "content":prompt}], tokenize=False,
                                       add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to("cuda")
        if inputs.input_ids.shape[1] > 3000:
            raise ValueError("Context cap exceeded")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            margin = None
            if limit == 40:
                labels = [tok.encode(" " + letter, add_special_tokens=False) for letter in "ABCD"]
                if any(len(label) != 1 for label in labels):
                    raise ValueError("Expected single-token answer labels")
                text += "Answer:"
                inputs = tok(text, return_tensors="pt").to("cuda")
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                values = logits[[label[0] for label in labels]]
                top = values.float().topk(2).values
                margin = float(top[0] - top[1])
                letter = "ABCD"[int(values.argmax())]
                output = "The correct answer is " + letter
                count = 0
            else:
                result = model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                        pad_token_id=tok.eos_token_id)
                count = result.shape[1]-inputs.input_ids.shape[1]
                output = tok.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        torch.cuda.synchronize()
        return output, {"seconds":time.perf_counter()-start, "wall_seconds":time.perf_counter()-call_start,
                        "peak_gpu_bytes":torch.cuda.max_memory_allocated(), "input_tokens":inputs.input_ids.shape[1],
                        "output_tokens":count, "model":name, "margin":margin}

    import statistics

    rows = []
    with Path("verification.jsonl").open("w") as out:
        for patient, _, question in cases:
            options = [question["answer_" + letter] for letter in "abcd"]
            if options.count(question["correct"]) != 1:
                raise ValueError(f"Ambiguous gold answer for {patient}")
            gold = "ABCD"[options.index(question["correct"])]
            task = question["question"] + "\n" + "\n".join(
                f"{label}: {option}" for label, option in zip("ABCD", options))
            rationale, reasoning_cost = call("3B", task + "\nCompare the options and explain your reasoning.", 240)
            initial, baseline_cost = call("3B", task + "\nIntermediate findings:\n" + rationale
                                          + "\nChoose the correct option A-D.", 40)
            check = task + "\nInitial rationale:\n" + rationale + "\nInitial answer: " + initial[-1]
            flat, flat_cost = call("3B", check + "\nIdentify the strongest support for the initial "
                                   "answer and check the best alternative against contradictory findings.", 160)
            support, support_cost = call("3B", check + "\nIdentify the strongest vignette evidence "
                                         "supporting the initial answer. Flag missing evidence.", 80)
            challenge, challenge_cost = call("3B", check + "\nIdentify the strongest alternative "
                                             "and any finding that contradicts the initial answer.", 80)
            arms = {"initial": initial[-1] == gold}
            costs = {"initial": [reasoning_cost, baseline_cost]}
            for name, review, review_costs in (
                ("flat", flat, [flat_cost]),
                ("graph", "Support:\n" + support + "\nChallenge:\n" + challenge,
                 [support_cost, challenge_cost]),
            ):
                revised, cost = call("3B", check + "\nReview:\n" + review
                                     + "\nChoose the correct option A-D after checking the review.", 40)
                arms[name] = revised[-1] == gold
                costs[name] = costs["initial"] + review_costs + [cost]
            row = {"patient": patient, "margin": baseline_cost["margin"], "correct": arms,
                   "cost": {name: {key: sum(entry[key] for entry in entries)
                                   for key in ("input_tokens", "output_tokens", "wall_seconds")}
                            for name, entries in costs.items()}}
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row), flush=True)

    chosen = set(sorted(range(len(rows)), key=lambda i: rows[i]["margin"])[:len(rows)//4])
    for index, row in enumerate(rows):
        for name in ("flat", "graph"):
            source = name if index in chosen else "initial"
            row["correct"][name + "_gated"] = row["correct"][source]
            row["cost"][name + "_gated"] = row["cost"][source]
    print(json.dumps({"items": len(rows), "reviewed_by_each_gated_arm": len(chosen),
                      "accuracy": {arm: statistics.mean(row["correct"][arm] for row in rows)
                                   for arm in rows[0]["correct"]},
                      "mean_cost": {arm: {key: statistics.mean(row["cost"][arm][key] for row in rows)
                                          for key in rows[0]["cost"][arm]}
                                    for arm in rows[0]["cost"]}}), flush=True)
    for arm, baseline in (("graph", "initial"), ("flat", "initial"), ("graph", "flat"),
                          ("graph_gated", "initial"), ("flat_gated", "initial"),
                          ("graph_gated", "flat_gated")):
        differences = [int(row["correct"][arm]) - int(row["correct"][baseline]) for row in rows]
        rng = random.Random(706)
        draws = sorted(statistics.mean(rng.choices(differences, k=len(rows))) for _ in range(4000))
        print(json.dumps({"arm": arm, "baseline": baseline, "gain": statistics.mean(differences),
                          "rescues": differences.count(1), "regressions": differences.count(-1),
                          "paired_bootstrap_95ci": [draws[100], draws[3899]]}), flush=True)


if __name__ == "__main__":
    main()

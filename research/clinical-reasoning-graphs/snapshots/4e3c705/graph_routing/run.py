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
    selected = sorted(random.Random(20261119).sample(
        [index for index in range(len(data)) if index not in pilot], 40))
    cases=[]
    for i in selected:
        r=data[i]
        q={"No":i,"question":r["question"],"correct":r["answer"]}
        q.update({"answer_"+letter.lower():r["options"][letter] for letter in "ABCD"})
        cases.append((f"medqa_{i}", {"texts":{}}, q))
    print(json.dumps({"dataset_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                      "selected_indices":selected,"cohort":"MedQA four-option mirror"}),flush=True)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "free_disk": __import__("shutil").disk_usage(ROOT).free,
                      "study": "40 disjoint MedQA development items"}), flush=True)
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
            if limit == 40:
                labels = [tok.encode(" " + letter, add_special_tokens=False) for letter in "ABCD"]
                if any(len(label) != 1 for label in labels):
                    raise ValueError("Expected single-token answer labels")
                text += "Answer:"
                inputs = tok(text, return_tensors="pt").to("cuda")
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                values = logits[[label[0] for label in labels]]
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
                        "output_tokens":count, "model":name}

    from collections import Counter
    import statistics

    totals = Counter()
    rows = []
    with Path("graph-sweep.jsonl").open("w") as out:
        for patient, _, question in cases:
            options = [question["answer_" + letter] for letter in "abcd"]
            if options.count(question["correct"]) != 1:
                raise ValueError(f"Ambiguous gold answer for {patient}")
            gold = "ABCD"[options.index(question["correct"])]
            task = question["question"] + "\n" + "\n".join(
                f"{label}: {option}" for label, option in zip("ABCD", options))
            cache = {}

            def invoke(model, prompt, limit):
                key = model, prompt, limit
                if key not in cache:
                    cache[key] = call(*key)
                return cache[key]

            fixed = [
                "Identify the decisive findings explicitly stated in the vignette.",
                "Identify and compare the two most plausible answer options.",
                "Identify the finding or medical principle that distinguishes those options.",
            ]
            plan, plan_cost = invoke("3B", task + "\nWrite exactly three lines: a case-specific "
                "evidence extraction question, a question comparing the leading options, and a "
                "question that would distinguish them. Prefix the lines E:, C:, and D:. "
                "Write questions only.", 160)
            matched = [re.search(rf"(?m)^\s*{label}:\s*([^\n]+)", plan) for label in "ECD"]
            usable_plan = all(matched) and all(match[1].strip().endswith("?") for match in matched)
            dynamic = [match[1].strip() for match in matched] if usable_plan else fixed
            totals["usable_plans"] += bool(usable_plan)
            randomized_node = random.Random(412 + question["No"]).randrange(3)

            def evaluate(steps=(), deps=(), strong=(), costs=(), reasoning=False):
                costs = list(costs)
                findings = []
                for index, step in enumerate(steps):
                    prior = "\n".join(findings[parent] for parent in deps[index])
                    prompt = task + "\nPrior findings:\n" + prior + (
                        "\nAnswer briefly and identify uncertainty. Subtask: " + step)
                    output, cost = invoke("3B" if index in strong else "1.5B", prompt, 80)
                    findings.append(output)
                    costs.append(cost)
                if reasoning:
                    output, cost = invoke("3B", task + "\nCompare the options and explain your reasoning.", 240)
                    findings.append(output)
                    costs.append(cost)
                evidence = "\nIntermediate findings:\n" + "\n".join(findings) if findings else ""
                answer, cost = invoke("3B", task + evidence + "\nChoose the correct option A-D.", 40)
                costs.append(cost)
                return {"correct": answer[-1] == gold, "calls": costs, "answer": answer}

            fork = ((), (), (0, 1))
            arms = {
                "direct": evaluate(),
                "direct_reasoning": evaluate(reasoning=True),
                "fixed_graph": evaluate(fixed, fork),
                "dynamic_graph": evaluate(dynamic, fork, costs=[plan_cost]),
                "dynamic_chain": evaluate(dynamic, ((), (0,), (0, 1)), costs=[plan_cost]),
                "dynamic_no_edges": evaluate(dynamic, ((), (), ()), costs=[plan_cost]),
                "dynamic_strong_nodes": evaluate(dynamic, fork, (0, 1, 2), [plan_cost]),
                "dynamic_targeted_upgrade": evaluate(dynamic, fork, (2,), [plan_cost]),
                "dynamic_random_upgrade": evaluate(dynamic, fork, (randomized_node,), [plan_cost]),
            }
            row = {name: result["correct"] for name, result in arms.items()}
            rows.append(row)
            out.write(json.dumps({"patient": patient, "plan": plan, "usable_plan": bool(usable_plan),
                                  "randomized_node": randomized_node, "arms": arms}) + "\n")
            out.flush()
            print(json.dumps({"patient": patient, "correct": row, "usable_plan": bool(usable_plan),
                              "cost": {name: {key: sum(call[key] for call in arm["calls"])
                                             for key in ("input_tokens", "output_tokens", "wall_seconds")}
                                       for name, arm in arms.items()}}), flush=True)

    comparisons = [("dynamic_graph", "fixed_graph"), ("dynamic_graph", "dynamic_chain"),
                   ("dynamic_graph", "dynamic_no_edges"),
                   ("dynamic_targeted_upgrade", "dynamic_random_upgrade"),
                   ("dynamic_targeted_upgrade", "dynamic_strong_nodes")]
    comparisons.extend((name, "direct_reasoning") for name in rows[0] if name != "direct_reasoning")
    print(json.dumps({"items": len(rows), **totals,
                      "accuracy": {name: statistics.mean(row[name] for row in rows)
                                   for name in rows[0]}}), flush=True)
    for variant, baseline in comparisons:
        differences = [int(row[variant]) - int(row[baseline]) for row in rows]
        rng = random.Random(706)
        draws = sorted(statistics.mean(rng.choices(differences, k=len(rows))) for _ in range(4000))
        print(json.dumps({"variant": variant, "baseline": baseline, "gain": statistics.mean(differences),
                          "rescues": differences.count(1), "regressions": differences.count(-1),
                          "paired_bootstrap_95ci": [draws[100], draws[3899]]}), flush=True)


if __name__ == "__main__":
    main()

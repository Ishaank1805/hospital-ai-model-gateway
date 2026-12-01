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
    from collections import Counter
    import math
    import hashlib
    import re
    import time
    import urllib.request
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = ROOT/"datasets/longhealth"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/"benchmark_v5.json"
    if not path.exists():
        url = "https://raw.githubusercontent.com/kbressem/LongHealth/479922279ce8fa528fe2cd87d854c6a2f8365d21/data/benchmark_v5.json"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != "82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45":
            raise ValueError("Dataset checksum mismatch")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45":
        raise ValueError("Cached dataset checksum mismatch")
    bench = json.loads(path.read_text())
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "free_disk": __import__("shutil").disk_usage(ROOT).free,
                      "study": "20-patient paired retrieval and node-budget pilot"}), flush=True)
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
        if inputs.input_ids.shape[1] > 4096:
            raise ValueError("Context cap exceeded")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            if limit == 40:
                labels = [tok.encode(" " + letter, add_special_tokens=False) for letter in "ABCDE"]
                if any(len(label) != 1 for label in labels):
                    raise ValueError("Expected single-token answer labels")
                text += "Answer:"
                inputs = tok(text, return_tensors="pt").to("cuda")
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                values = logits[[label[0] for label in labels]]
                letter = "ABCDE"[int(values.argmax())]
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

    out = Path("graph-pilot.jsonl").open("w")
    cases = [(patient, chart, q) for patient, chart in sorted(bench.items()) for q in chart["questions"][:1]]
    summaries = []
    for patient, chart, q in cases:
        options = [q["answer_"+a] for a in "abcde"]
        if options.count(q["correct"]) != 1:
            continue
        query = set(re.findall(r"\w+",q["question"].lower()))
        option_query = query | set(re.findall(r"\w+", " ".join(options).lower()))
        passages = []
        for source, doc in sorted(chart["texts"].items()):
            words = doc.split()
            for offset in range(0, len(words), 100):
                passage = " ".join(words[offset:offset + 100])
                tokens = set(re.findall(r"\w+", passage.lower()))
                passages.append((source, offset, passage, tokens))
        frequency = Counter(token for _, _, _, tokens in passages for token in tokens)
        idf = {token: math.log((len(passages) + 1) / (count + .5))
               for token, count in frequency.items()}
        rankings = {
            "original": lambda row: (len(query & row[3]), *row[:3]),
            "option_idf": lambda row: (sum(idf[token] for token in sorted(option_query & row[3])), *row[:3]),
        }
        task=q["question"]+"\n"+"\n".join(f"{a}: {t}" for a,t in zip("ABCDE",options))
        planner, pcost=call("3B",
            "Plan a clinical chart question as a DAG of 2 to 4 nodes. Return only JSON "
            '{"nodes":[{"id":0,"task":"specific check","deps":[],"type":"extract"}]}. '
            "Use sequential integer IDs, dependencies only on smaller IDs, and types "
            "extract, temporal, integrate. Do not answer.\n"+task, 280)
        valid=False
        try:
            graph=json.loads(planner[planner.index("{"):planner.rindex("}")+1])
            nodes=graph["nodes"]
            valid=2<=len(nodes)<=4 and all(n["id"]==i and isinstance(n["task"],str)
                and n["type"] in ("extract","temporal","integrate")
                and isinstance(n["deps"],list) and all(type(d)==int and 0<=d<i for d in n["deps"])
                for i,n in enumerate(nodes))
        except (ValueError,KeyError,TypeError):
            nodes=[]
        record={"patient":patient, "question_id":q["No"],"graph_valid":valid,"planner":planner,"planner_cost":pcost,"arms":{}}
        for retrieval, rank in rankings.items():
            evidence = "\n".join(f"[{source}] {text}" for source, _, text, _
                                 in sorted(passages, key=rank, reverse=True)[:4])
            for mode, budget in (("direct", 0), ("graph", 90), ("linear", 90),
                                 ("graph", 180), ("linear", 180), ("routed", 180)):
                arm = f"{retrieval}/{mode}/{budget}"
                costs = []
                outputs = {}
                if mode != "direct" and not valid:
                    record["arms"][arm] = {"status": "invalid_graph"}
                    continue
                if mode != "direct":
                    for i, node in enumerate(nodes):
                        deps = range(i) if mode == "linear" else node["deps"]
                        previous = "\n".join(f"Node {d}: {outputs[d]}" for d in deps)
                        model = "3B" if mode == "routed" and (
                            node["type"] != "extract" or len(node["deps"]) > 1) else "1.5B"
                        outputs[i], cost = call(model, "Use only documented evidence. State missing evidence explicitly. "
                                                "Answer this intermediate task briefly.\n"
                                                + evidence + "\n" + previous + "\n" + node["task"], budget)
                        costs.append(cost)
                prompt = "Use the chart evidence to answer. Return 'The correct answer is X' with one letter A-E.\n" + evidence + "\n"
                if outputs:
                    prompt += "Intermediate findings:\n" + "\n".join(outputs.values()) + "\n"
                answer, cost = call("3B", prompt + task, 40)
                costs.append(cost)
                match = re.search(r"correct answer is\s*:?\s*([A-E])", answer, re.I)
                correct = bool(match and options[ord(match[1].upper()) - ord("A")] == q["correct"])
                record["arms"][arm] = {"answer": answer, "correct": correct, "calls": costs, "nodes": outputs}
        summaries.append(record["arms"])
        out.write(json.dumps(record)+"\n");out.flush()
        print(json.dumps({"patient":patient,"valid":valid,
                          "correct":{k:v.get("correct") for k,v in record["arms"].items()}}),flush=True)
    out.close()
    import numpy as np

    for arm in summaries[0]:
        retrieval, _, _ = arm.split("/")
        reference = f"{retrieval}/direct/0"
        direct = np.array([item[reference]["correct"] for item in summaries], dtype=int)
        values = np.array([item[arm].get("correct", item[reference]["correct"])
                           for item in summaries], dtype=int)
        delta = values - direct
        rng = np.random.default_rng(762)
        interval = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"arm": arm, "accuracy_with_direct_fallback": float(values.mean()),
                          "valid_cases": sum("correct" in item[arm] for item in summaries),
                          "gain_vs_same_context_direct": float(delta.mean()), "paired_95ci": interval.tolist()}), flush=True)



if __name__ == "__main__":
    main()

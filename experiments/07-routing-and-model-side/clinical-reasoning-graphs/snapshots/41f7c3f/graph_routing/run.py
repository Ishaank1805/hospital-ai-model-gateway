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
    from study_analysis import main as analyze
    analyze()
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
    selected=sorted(random.Random(20261118).sample(range(len(data)),100))
    cases=[]
    for i in selected:
        r=data[i]
        q={"No":i,"question":r["question"],"correct":r["answer"]}
        q.update({"answer_"+letter.lower():r["options"][letter] for letter in "ABCD"})
        cases.append((f"medqa_{i}", {"texts":{}}, q))
    print(json.dumps({"dataset_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                      "selected_indices":selected,"cohort":"MedQA four-option mirror"}),flush=True)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "free_disk": __import__("shutil").disk_usage(ROOT).free,
                      "study": "100 MedQA items; no clinician graph references"}), flush=True)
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

    out = Path("graph-pilot.jsonl").open("w")
    for patient, chart, q in cases:
        options = [q["answer_"+a] for a in "abcd"]
        if options.count(q["correct"]) != 1:
            continue
        query = set(re.findall(r"\w+",q["question"].lower()))
        passages = []
        for source, doc in sorted(chart["texts"].items()):
            words=doc.split()
            for i in range(0,len(words),100):
                passage=" ".join(words[i:i+100])
                score=len(query & set(re.findall(r"\w+",passage.lower())))
                passages.append((score,source,i,passage))
        evidence="\n".join(f"[{s}] {p}" for _,s,_,p in sorted(passages,reverse=True)[:4])
        evidence = "Use the clinical vignette and medical knowledge. No external chart is provided."
        task=q["question"]+"\n"+"\n".join(f"{a}: {t}" for a,t in zip("ABCD",options))
        planner, pcost=call("3B",
            "Plan a clinical vignette question as a DAG of 2 to 4 nodes. Return only JSON "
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
        for arm in ("direct_small","direct_strong","graph_small","graph_strong","graph_small_strong_synthesis","linear_small_strong_synthesis","graph_routed"):
            costs=[]
            outputs={}
            if arm.startswith("direct"):
                model="1.5B" if arm=="direct_small" else "3B"
            elif not valid:
                record["arms"][arm]={"status":"invalid_graph"}
                continue
            else:
                for i,n in enumerate(nodes):
                    deps=list(range(i)) if arm=="linear_small_strong_synthesis" else n["deps"]
                    previous="\n".join(f"Node {d}: {outputs[d]}" for d in deps)
                    model="3B" if arm=="graph_strong" or (arm=="graph_routed" and (n["type"]!="extract" or len(n["deps"])>1)) else "1.5B"
                    outputs[i],cost=call(model, "Use the clinical vignette and medical knowledge. State uncertainty explicitly. "
                        "Answer this intermediate task briefly.\n"+evidence+"\n"+previous+"\n"+n["task"],90)
                    costs.append(cost)
                model="1.5B" if arm=="graph_small" else "3B"
            prompt="Use the chart evidence to answer. Return 'The correct answer is X' with one letter A-D.\n"+evidence+"\n"
            if outputs:
                prompt+="Intermediate findings:\n"+"\n".join(outputs.values())+"\n"
            answer,cost=call(model,prompt+task,40)
            costs.append(cost)
            match=re.search(r"correct answer is\s*:?\s*([A-D])",answer,re.I)
            correct=bool(match and options[ord(match[1].upper())-ord("A")]==q["correct"])
            record["arms"][arm]={"answer":answer,"correct":correct,"calls":costs,"nodes":outputs}
        out.write(json.dumps(record)+"\n");out.flush()
        print(json.dumps({"patient":patient,"valid":valid,
                          "correct":{k:v.get("correct") for k,v in record["arms"].items()}}),flush=True)
    out.close()


if __name__ == "__main__":
    main()

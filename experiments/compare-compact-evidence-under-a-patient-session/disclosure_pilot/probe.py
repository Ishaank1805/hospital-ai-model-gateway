import random
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

COHORT = Path.home() / "tah/datasets/longhealth/benchmark_v5.json"
LABELS = "ABCDE"
MAX_INPUT_TOKENS = 2500
MODELS = {
    "edge": ("2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "cloud": ("9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}
raw = COHORT.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45"
benchmark = json.loads(raw)
cases = []
for patient_id, patient in sorted(benchmark.items()):
    questions = random.Random(f"403:{patient_id}").sample(patient["questions"], 8)
    for question in questions:
        notes = list(patient["texts"].values())
        random.Random(f"403:{patient_id}:{question['No']}").shuffle(notes)
        cases.append({
            "id": f"{patient_id}:{question['No']}", "patient_id": patient_id,
            "documents": "\n\n-------------- NEW DOCUMENT --------------\n\n".join(notes),
            "question": question["question"], "correct": question["correct"],
            "options": "\n".join(f"{label}: {question[f'answer_{label.lower()}']}" for label in LABELS),
        })
assert len(cases) == len({case["id"] for case in cases}) == 160
assert len(benchmark) == 20

def score(role):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    size, rev = MODELS[role]
    path = Path(f"/scratch/anivarth/models/Qwen3.5-{size}-{rev}")
    assert (path / ".download-complete").read_text().strip() == rev
    assert torch.cuda.device_count() == 4
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, dtype=torch.float16,
        device_map="balanced",
        max_memory={i: "9GiB" for i in range(4)}, attn_implementation="sdpa",
    ).eval()
    devices = sorted({str(x.device) for x in model.parameters()})
    assert devices == [f"cuda:{i}" for i in range(4)], devices
    print(json.dumps({"role": role, "revision": rev, "devices": devices,
                      "torch": torch.__version__, "transformers": transformers.__version__,
                      "cohort_sha256": hashlib.sha256(COHORT.read_bytes()).hexdigest()}), flush=True)
    ids = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    assert all(len(ids_for_label) == 1 for ids_for_label in ids)
    ids = [row[0] for row in ids]
    chunks = re.compile(r"\w+")
    arms = ["full", "ranked", "excerpt"]
    with Path(f"{role}.jsonl").open("w") as stream, torch.inference_mode():
        for n, case in enumerate(cases, start=1):
            for arm in arms:
                chart = case["documents"]
                if arm == "excerpt":
                    sections = chart.split("\n\n-------------- NEW DOCUMENT --------------\n\n")
                    terms = set(chunks.findall(case["question"].lower()))
                    chart = max(sections, key=lambda x: len(terms & set(chunks.findall(x.lower()))))
                if arm == "ranked":
                    separator = "\n\n-------------- NEW DOCUMENT --------------\n\n"
                    sections = chart.split(separator)
                    terms = set(chunks.findall(case["question"].lower()))
                    section_terms = [set(chunks.findall(section.lower())) for section in sections]
                    weights = {word: np.log((len(sections) + 1) /
                                            (1 + sum(word in part for part in section_terms)))
                               for word in sorted(terms)}
                    date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", case["question"])
                    def relevance(index):
                        exact_date = date is not None and sections[index].startswith(f"Encounter date: {date[0]}")
                        return (exact_date, sum(weight for term, weight in weights.items()
                                                if term in section_terms[index]))
                    order = sorted(range(len(sections)), key=relevance, reverse=True)
                    chart = separator.join(sections[index] for index in order)
                original_bytes = len(chart.encode())
                while True:
                    prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": f"Chart:\n{chart}\n\n{case['question']}\n{case['options']}\nAnswer with the letter only."}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                    excess = inputs.input_ids.shape[-1] - MAX_INPUT_TOKENS
                    if excess <= 0:
                        break
                    assert chart, "Question and options exceed context budget"
                    chart = chart[:max(0, len(chart) - max(64, 3 * excess))]
                inputs = inputs.to(model.get_input_embeddings().weight.device)
                begin = time.perf_counter()
                result = model(**inputs, logits_to_keep=1, use_cache=False, output_hidden_states=False)
                logits = result.logits[0, -1, ids].float().cpu().numpy()
                assert np.isfinite(logits).all(), (role, case["id"], arm)
                row = {"id": case["id"], "arm": arm, "logits": logits.tolist(),
                       "input_tokens": int(inputs.input_ids.shape[-1]), "chart_bytes": len(chart.encode()),
                       "seconds": time.perf_counter() - begin,
                       "truncated": len(chart.encode()) < original_bytes}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                del result
            if n % 10 == 0:
                print(json.dumps({"role": role, "scored": n}), flush=True)

def evaluate():
    arms = ("full", "ranked", "excerpt")
    def load(role):
        rows = [json.loads(line) for line in Path(f"{role}.jsonl").read_text().splitlines()]
        indexed = {(r["id"],r["arm"]):r for r in rows}
        assert len(rows)==len(indexed)==len(cases)*len(arms)
        return [[indexed[c["id"],arm] for c in cases] for arm in arms]

    edge_prefix, edge_ranked, _ = load("edge")
    cloud_prefix, cloud_ranked, excerpt = load("cloud")
    gold = np.asarray([next(LABELS.index(o[0]) for o in c["options"].splitlines()
                            if o[3:]==c["correct"]) for c in cases])
    def predict(rows):
        return np.asarray([r["logits"] for r in rows]).argmax(axis=1)

    ep, er, cp, cr, ex = map(predict,(edge_prefix,edge_ranked,cloud_prefix,cloud_ranked,excerpt))
    logits = np.sort(np.asarray([r["logits"] for r in edge_ranked]),axis=1)
    order = np.argsort(logits[:,-1]-logits[:,-2],kind="stable")
    gate = np.zeros(len(cases),dtype=bool)
    gate[order[:40]] = True
    fallback = gate & (er!=ex)
    two_stage = np.where(fallback,cr,er)
    budget = sum(r["chart_bytes"] for r,send in zip(excerpt,gate) if send)
    budget += sum(r["chart_bytes"] for r,send in zip(cloud_ranked,fallback) if send)
    direct = np.zeros_like(gate)
    remaining = budget
    for index in order:
        cost = cloud_ranked[index]["chart_bytes"]
        if cost <= remaining:
            direct[index] = True
            remaining -= cost

    rng=np.random.default_rng(403)
    groups = np.array([[i for i,c in enumerate(cases) if c["patient_id"]==pid]
                       for pid in sorted(benchmark)])
    samples = groups[rng.integers(0, len(groups), size=(5000,len(groups)))].reshape(5000,-1)
    def report(policy, pred, sent):
        correct = pred==gold
        comparisons={}
        for label,ref in (("ranked_edge",er),("two_stage_ranked",two_stage)):
            delta=correct.astype(float)-(ref==gold)
            comparisons[label]={"gain":delta.mean(),
                                "paired_95ci":np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist()}
        print(json.dumps({"policy":policy,"items":len(cases),"accuracy":correct.mean(),
                          "cloud_calls":sum(int(mask.sum()) for _,mask in sent),
                          "chart_bytes":sum(r["chart_bytes"] for rows,mask in sent
                                            for r,use in zip(rows,mask) if use),
                          "comparisons":comparisons}),flush=True)

    report("prefix_edge",ep,[])
    report("ranked_edge",er,[])
    report("prefix_fallback",np.where(fallback,cp,er),[(excerpt,gate),(cloud_prefix,fallback)])
    report("two_stage_ranked",two_stage,[(excerpt,gate),(cloud_ranked,fallback)])
    report("direct_ranked_40",np.where(gate,cr,er),[(cloud_ranked,gate)])
    report("direct_ranked_matched_bytes",np.where(direct,cr,er),[(cloud_ranked,direct)])
    report("always_ranked_cloud",cr,[(cloud_ranked,np.ones_like(gate))])

if sys.argv[1] == "evaluate":
    evaluate()
else:
    score(sys.argv[1])

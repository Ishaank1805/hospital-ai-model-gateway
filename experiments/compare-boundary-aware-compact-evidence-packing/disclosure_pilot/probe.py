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
excluded = []
for patient_id, patient in sorted(benchmark.items()):
    original = {q["No"] for q in random.Random(f"403:{patient_id}").sample(patient["questions"], 8)}
    for question in patient["questions"]:
        if question["No"] in original:
            continue
        options = [question[f"answer_{label.lower()}"] for label in LABELS]
        if options.count(question["correct"]) != 1 or any("\n" in option for option in options):
            excluded.append(f"{patient_id}:{question['No']}")
            continue
        notes = list(patient["texts"].values())
        random.Random(f"403:{patient_id}:{question['No']}").shuffle(notes)
        cases.append({
            "id": f"{patient_id}:{question['No']}", "patient_id": patient_id,
            "documents": "\n\n-------------- NEW DOCUMENT --------------\n\n".join(notes),
            "question": question["question"], "correct": question["correct"],
            "options": "\n".join(f"{label}: {question[f'answer_{label.lower()}']}" for label in LABELS),
        })
assert len(cases) == len({case["id"] for case in cases})
assert len(cases) + len(excluded) == sum(len(p["questions"])-8 for p in benchmark.values())
print(json.dumps({"items":len(cases),"excluded_ambiguous_or_multiline":excluded}),flush=True)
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
    arms = ["passages", "bounded"]
    with Path(f"{role}.jsonl").open("w") as stream, torch.inference_mode():
        for n, case in enumerate(cases, start=1):
            for arm in arms:
                chart = case["documents"]
                separator = "\n\n-------------- NEW DOCUMENT --------------\n\n"
                notes = chart.split(separator)
                terms = set(chunks.findall(case["question"].lower()))
                note = max(notes, key=lambda text: len(terms & set(chunks.findall(text.lower()))))
                budget = min(2400, len(note.encode()), sum(len(n.encode()) for n in notes)//10)
                passages=[]
                for note_text in notes:
                    if arm=="passages":
                        words=note_text.split()
                        passages.extend(" ".join(words[k:k+90]) for k in range(0,len(words),90))
                        continue
                    current=[]
                    for segment in re.split(r"\n+|(?<=[.!?])\s+", note_text):
                        words=segment.split()
                        for start in range(0,len(words),90):
                            part=words[start:start+90]
                            if len(current)+len(part)>90:
                                passages.append(" ".join(current))
                                current=[]
                            current.extend(part)
                    if current:
                        passages.append(" ".join(current))
                vocabulary=[set(chunks.findall(text.lower())) for text in passages]
                weights={term:np.log((len(passages)+1)/(1+sum(term in row for row in vocabulary)))
                         for term in sorted(terms)}
                def relevance(k):
                    return sum(weight for term,weight in weights.items() if term in vocabulary[k])

                order=sorted(range(len(passages)),key=relevance,reverse=True)
                chart="\n\n".join(passages[k] for k in order).encode()[:budget].decode(errors="ignore")
                assert 0 < len(chart.encode()) <= budget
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
                       "truncated": len(chart.encode()) < original_bytes, "budget": budget, "payload": chart}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                del result
            if n % 10 == 0:
                print(json.dumps({"role": role, "scored": n}), flush=True)

def evaluate():
    rows = [json.loads(line) for line in Path("cloud.jsonl").read_text().splitlines()]
    indexed = {(r["id"],r["arm"]):r for r in rows}
    assert len(rows)==len(indexed)==2*len(cases)
    gold=np.array([next(LABELS.index(o[0]) for o in c["options"].splitlines() if o[3:]==c["correct"]) for c in cases])
    groups=[np.flatnonzero([c["patient_id"] == patient for c in cases]) for patient in sorted(benchmark)]
    draws=np.random.default_rng(403).integers(0,len(groups),size=(5000,len(groups)))
    denominator=np.asarray([len(group) for group in groups])[draws].sum(axis=1)
    baseline=None
    for arm in ("passages","bounded"):
        selected=[indexed[c["id"],arm] for c in cases]
        assert all(r["chart_bytes"]<=r["budget"] and not r["truncated"] for r in selected)
        correct=np.array([np.argmax(r["logits"]) for r in selected])==gold
        if baseline is None:
            baseline=correct
        delta=correct.astype(float)-baseline
        print(json.dumps({"arm":arm,"items":len(cases),"patients":len(groups),"accuracy":correct.mean(),
                          "mean_chart_bytes":np.mean([r["chart_bytes"] for r in selected]),
                          "gain_vs_passages":delta.mean(),
                          "paired_95ci":np.quantile(np.asarray([delta[group].sum() for group in groups])[draws].sum(axis=1)/denominator,[.025,.975]).tolist()}),flush=True)

if sys.argv[1]=="evaluate":
    evaluate()
else:
    score(sys.argv[1])

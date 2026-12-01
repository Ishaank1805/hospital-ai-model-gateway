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
    arms = ["ranked"]
    with Path(f"{role}.jsonl").open("w") as stream, torch.inference_mode():
        for n, case in enumerate(cases, start=1):
            for arm in arms:
                chart = case["documents"]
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
    root=Path.home()/"tah/engine/runs"
    calibration=root/"ca548f7a-d4ac-44a5-bdfd-f214c0f49bf8"/"repo/disclosure_pilot/edge.jsonl"
    cached=root/"c657e945-0a79-4bd4-adc0-186fbf36b2de"/"repo/disclosure_pilot/cloud.jsonl"
    def read(path,arms,ids):
        raw=path.read_bytes()
        rows=[json.loads(line) for line in raw.splitlines() if line]
        indexed={(r["id"],r["arm"]):r for r in rows if r["arm"] in arms}
        assert set(indexed)=={(i,arm) for i in ids for arm in arms}
        assert sum(r["arm"] in arms for r in rows)==len(indexed)
        print(json.dumps({"source":str(path.parent.parent.parent.name),"sha256":hashlib.sha256(raw).hexdigest()}))
        return [[indexed[i,arm] for i in ids] for arm in arms]

    ids=[c["id"] for c in cases]
    calibration_ids=[f"{pid}:{q['No']}" for pid,patient in sorted(benchmark.items())
                     for q in random.Random(f"403:{pid}").sample(patient["questions"],8)]
    assert len(set(calibration_ids))==160 and not set(ids)&set(calibration_ids)
    training,=read(calibration,["ranked"],calibration_ids)
    edge,=read(Path("edge.jsonl").resolve(),["ranked"],ids)
    single,passages=read(cached,["single_note","passages"],ids)
    def margin(rows):
        values=np.sort(np.asarray([r["logits"] for r in rows]),axis=1)
        return values[:,-1]-values[:,-2]

    calibration_margins=margin(training)
    edge_margins=margin(edge)
    gate=np.zeros(len(cases),dtype=bool)
    groups=[np.flatnonzero([c["patient_id"]==pid for c in cases]) for pid in sorted(benchmark)]
    for index,group in enumerate(groups):
        threshold=np.quantile(np.delete(calibration_margins,np.arange(index*8,index*8+8)),.25)
        gate[group]=edge_margins[group]<threshold
    gold=np.array([next(LABELS.index(o[0]) for o in c["options"].splitlines() if o[3:]==c["correct"]) for c in cases])
    local=np.array([np.argmax(r["logits"]) for r in edge])
    draws=np.random.default_rng(403).integers(0,len(groups),size=(5000,len(groups)))
    counts=np.array([len(g) for g in groups])[draws].sum(axis=1)
    reference=local==gold
    for arm,rows in (("local",edge),("single",single),("passages",passages)):
        used=gate if arm!="local" else np.zeros_like(gate)
        output=np.where(used,[np.argmax(r["logits"]) for r in rows],local)
        correct=output==gold
        if arm=="single":
            single_correct=correct
        base=single_correct if arm=="passages" else reference
        delta=correct.astype(float)-base
        cluster=np.array([delta[g].sum() for g in groups])
        print(json.dumps({"arm":arm,"items":len(cases),"patients":len(groups),"accuracy":correct.mean(),
                          "cloud_calls":int(used.sum()),"chart_bytes":sum(r["chart_bytes"] for r,u in zip(rows,used) if u),
                          "reference":"single" if arm=="passages" else "local",
                          "gain":delta.mean(),
                          "paired_95ci":np.quantile(cluster[draws].sum(axis=1)/counts,[.025,.975]).tolist()}),flush=True)

if sys.argv[1]=="evaluate":
    evaluate()
else:
    score(sys.argv[1])

import gzip
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

COHORT = Path("cohort.jsonl.gz")
LABELS = "ABCDE"
MAX_INPUT_TOKENS = 2500
MODELS = {
    "edge": ("2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "cloud": ("9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}
with gzip.open(COHORT, "rt") as stream:
    cases = [json.loads(line) for line in stream]
assert len(cases) == len({case["patient_id"] for case in cases}) == 240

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
        device_map={"": 0} if role == "edge" else "balanced",
        max_memory={i: "9GiB" for i in range(4)}, attn_implementation="sdpa",
    ).eval()
    devices = sorted({str(x.device) for x in model.parameters()})
    assert devices == (["cuda:0"] if role == "edge" else [f"cuda:{i}" for i in range(4)]), devices
    print(json.dumps({"role": role, "revision": rev, "devices": devices,
                      "torch": torch.__version__, "transformers": transformers.__version__,
                      "cohort_sha256": hashlib.sha256(COHORT.read_bytes()).hexdigest()}), flush=True)
    ids = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    assert all(len(ids_for_label) == 1 for ids_for_label in ids)
    ids = [row[0] for row in ids]
    chunks = re.compile(r"\w+")
    arms = ["full"] if role == "edge" else ["full", "ranked", "excerpt"]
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
                result = model(**inputs, logits_to_keep=1, use_cache=False, output_hidden_states=role == "edge")
                logits = result.logits[0, -1, ids].float().cpu().numpy()
                assert np.isfinite(logits).all(), (role, case["id"], arm)
                row = {"id": case["id"], "arm": arm, "logits": logits.tolist(),
                       "input_tokens": int(inputs.input_ids.shape[-1]), "chart_bytes": len(chart.encode()),
                       "seconds": time.perf_counter() - begin,
                       "truncated": len(chart.encode()) < original_bytes}
                if role == "edge":
                    hidden = result.hidden_states
                    row["hidden"] = [hidden[i][0, -1].float().cpu().tolist() for i in (len(hidden)//3, len(hidden)-1)]
                    assert np.isfinite(row["hidden"]).all()
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                del result
            if n % 10 == 0:
                print(json.dumps({"role": role, "scored": n}), flush=True)

def evaluate():
    rows = [json.loads(line) for line in Path("cloud.jsonl").read_text().splitlines()]
    indexed = {(r["id"], r["arm"]): r for r in rows}
    arms = ("full", "ranked", "excerpt")
    assert len(rows) == len(indexed) == len(cases) * len(arms)
    test = [case for case in cases if case["split"] == "evaluation"]
    gold = np.array([next(LABELS.index(option[0]) for option in c["options"].splitlines()
                          if option[3:] == c["correct"]) for c in test])
    draws = np.random.default_rng(403).integers(0, len(test), size=(5000, len(test)))
    for arm in arms:
        selected = [indexed[c["id"], arm] for c in test]
        correct = np.asarray([np.argmax(r["logits"]) for r in selected]) == gold
        if arm == "full":
            baseline = correct
        delta = correct.astype(float) - baseline
        print(json.dumps({"arm": arm, "items": len(test), "accuracy": correct.mean(),
                          "gain_vs_prefix": delta.mean(),
                          "paired_95ci": np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist(),
                          "truncated": sum(r["truncated"] for r in selected),
                          "mean_chart_bytes": np.mean([r["chart_bytes"] for r in selected]),
                          "mean_seconds": np.mean([r["seconds"] for r in selected])}), flush=True)

if sys.argv[1] == "evaluate":
    evaluate()
else:
    score(sys.argv[1])

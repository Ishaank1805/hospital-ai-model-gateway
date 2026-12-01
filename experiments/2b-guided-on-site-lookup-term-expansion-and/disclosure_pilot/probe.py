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
with gzip.open(COHORT,"rt") as stream:
    cases=[json.loads(line) for line in stream]
assert len(cases)==len({case["patient_id"] for case in cases})==160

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
    arms = ["raw", "masked"]
    with Path(f"{role}.jsonl").open("w") as stream, torch.inference_mode():
        for n, case in enumerate(cases, start=1):
            for arm in arms:
                chart = case["documents"]
                separator = "\n\n-------------- NEW DOCUMENT --------------\n\n"
                notes = chart.split(separator)
                terms = set(chunks.findall(case["question"].lower()))
                note = max(notes, key=lambda text: len(terms & set(chunks.findall(text.lower()))))
                budget = min(2400, len(note.encode()), sum(len(n.encode()) for n in notes)//10)
                passages = []
                for note_text in notes:
                    words = note_text.split()
                    passages.extend(" ".join(words[k:k+90]) for k in range(0,len(words),90))
                vocabularies=[set(chunks.findall(text.lower())) for text in passages]
                weights={term:np.log((len(passages)+1)/(1+sum(term in part for part in vocabularies)))
                         for term in sorted(terms)}
                order=sorted(range(len(passages)),
                             key=lambda k:sum(w for t,w in weights.items() if t in vocabularies[k]),
                             reverse=True)
                chart="\n\n".join(passages[k] for k in order).encode()[:budget].decode(errors="ignore")
                assert 0 < len(chart.encode()) <= budget
                question = case["question"]
                options = case["options"]
                raw_chart_bytes = len(chart.encode())
                date_pattern = r"\b\d{4}-\d{2}-\d{2}\b"
                provider_pattern = r"(?im)^(Provider:[ \t]*)([^\r\n]+)"
                if arm == "masked":
                    dates = sorted(set(re.findall(date_pattern,chart+"\n"+question+"\n"+options)))
                    # Request-local, order-preserving date references. Never send the map.
                    labels={date:f"Encounter {index+1}" for index,date in enumerate(dates)}
                    chart,question,options = [re.sub(date_pattern,lambda m: labels[m[0]],text)
                                              for text in (chart,question,options)]
                    chart = re.sub(provider_pattern,r"\1[provider]",chart)
                visible = chart+"\n"+question+"\n"+options
                date_count = len(set(re.findall(date_pattern,visible)))
                provider_fields = sum(value.strip()!="[provider]" for _,value in re.findall(provider_pattern,visible))
                original_bytes = len(chart.encode())
                while True:
                    prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": f"Chart:\n{chart}\n\n{question}\n{options}\nAnswer with the letter only."}],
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
                       "truncated": len(chart.encode()) < original_bytes, "budget": budget, "raw_chart_bytes": raw_chart_bytes,
                       "visible_bytes":len(visible.encode()),"exact_date_strings":date_count,
                       "provider_field_count":provider_fields}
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
    rng=np.random.default_rng(403)
    kinds=("cc-date","cc-dx")
    groups=[np.flatnonzero([case["kind"]==kind for case in cases]) for kind in kinds]
    assert all(len(group)==80 for group in groups)
    draws=np.column_stack([rng.choice(group,size=(5000,len(group))) for group in groups])
    baseline=None
    for arm in ("raw","masked"):
        selected=[indexed[c["id"],arm] for c in cases]
        assert all(r["raw_chart_bytes"]<=r["budget"] and not r["truncated"] for r in selected)
        correct=np.array([np.argmax(r["logits"]) for r in selected])==gold
        if baseline is None:
            baseline=correct
        delta=correct.astype(float)-baseline
        print(json.dumps({"arm":arm,"items":len(cases),"patients":len(cases),"accuracy":correct.mean(),
                          "accuracy_by_kind":{kind:correct[group].mean() for kind,group in zip(kinds,groups)},
                          "mean_visible_bytes":np.mean([r["visible_bytes"] for r in selected]),
                          "mean_exact_date_strings":np.mean([r["exact_date_strings"] for r in selected]),
                          "mean_provider_fields":np.mean([r["provider_field_count"] for r in selected]),
                          "mean_chart_bytes":np.mean([r["chart_bytes"] for r in selected]),
                          "gain_vs_raw":delta.mean(),
                          "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}),flush=True)

if sys.argv[1]=="evaluate":
    evaluate()
else:
    score(sys.argv[1])

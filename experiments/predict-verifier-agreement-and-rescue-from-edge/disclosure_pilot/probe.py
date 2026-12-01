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
    arms = ["full"] if role == "edge" else ["excerpt", "full"]
    with Path(f"{role}.jsonl").open("w") as stream, torch.inference_mode():
        for n, case in enumerate(cases, start=1):
            for arm in arms:
                chart = case["documents"]
                if arm == "excerpt":
                    sections = chart.split("\n\n-------------- NEW DOCUMENT --------------\n\n")
                    terms = set(chunks.findall(case["question"].lower()))
                    chart = max(sections, key=lambda x: len(terms & set(chunks.findall(x.lower()))))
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
    def read(role, arms):
        rows = [json.loads(line) for line in Path(f"{role}.jsonl").read_text().splitlines()]
        indexed = {(r["id"],r["arm"]): r for r in rows}
        assert len(rows) == len(indexed) == len(cases)*len(arms)
        return [[indexed[c["id"],arm] for c in cases] for arm in arms]
    edge, = read("edge", ["full"])
    excerpt, full = read("cloud", ["excerpt","full"])
    logits, other, fallback = [np.asarray([r["logits"] for r in rows]) for rows in (edge,excerpt,full)]
    a,b,f = [x.argmax(axis=1) for x in (logits,other,fallback)]
    gold = np.array([next(LABELS.index(s[0]) for s in c["options"].splitlines() if s[3:]==c["correct"]) for c in cases])
    agreement = a==b
    routed = np.where(agreement,a,f)
    gain = (routed==gold).astype(float) - (a==gold)
    dev = np.array([c["split"]=="development" for c in cases])
    test = ~dev
    features = {"logits": logits-logits.mean(axis=1,keepdims=True)}
    for i,name in enumerate(("early","late")):
        features[name] = np.asarray([r["hidden"][i] for r in edge])
    margin = np.sort(logits,axis=1)[:,-1] - np.sort(logits,axis=1)[:,-2]
    probabilities = np.exp(logits - logits.max(axis=1,keepdims=True))
    confidence = probabilities.max(axis=1) / probabilities.sum(axis=1)
    rng = np.random.default_rng(403)
    draws = rng.integers(0,test.sum(),size=(5000,test.sum()))
    def ridge(x,y):
        mu = x[dev].mean(axis=0)
        scale = x[dev].std(axis=0)
        x = (x-mu)/np.maximum(scale,1e-5)
        x /= np.sqrt(x.shape[1])
        t = x[dev]
        center = y[dev].mean(axis=0)
        return x[test] @ t.T @ np.linalg.solve(t @ t.T + 0.1*np.eye(len(t)),y[dev]-center) + center
    test_rows = np.flatnonzero(test)
    ranks = {"margin": -margin[test]}
    targets = {"disagreement": (~agreement).astype(float), "gain": gain,
               "cloud_logits": other-other.mean(axis=1,keepdims=True)}
    for name,x in features.items():
        for target,y in targets.items():
            p = ridge(x,y)
            ranks[f"{name}_{target}"] = -p[np.arange(test.sum()),a[test]] if target=="cloud_logits" else p
    def top(rank, quota):
        selected = np.zeros(test.sum(), dtype=bool)
        selected[np.argsort(-rank,kind="stable")[:quota]] = True
        return selected
    def summarize(name,selected,baseline):
        pred = np.where(selected, routed[test], a[test])
        correct = pred == gold[test]
        delta = correct.astype(float)-baseline
        fallback_calls = selected & ~agreement[test]
        bytes_sent = sum(excerpt[i]["chart_bytes"] for i in test_rows[selected])
        bytes_sent += sum(full[i]["chart_bytes"] for i in test_rows[fallback_calls])
        disagreement_count = (~agreement[test]).sum()
        print(json.dumps({"policy":name,"items":int(test.sum()),"accuracy":correct.mean(),
                          "excerpt_calls":int(selected.sum()),"fallback_calls":int(fallback_calls.sum()),
                          "chart_bytes":bytes_sent,
                          "disagreements_detected":int((selected & ~agreement[test]).sum()),
                          "disagreements_total":int(disagreement_count),
                          "rescues":int((correct & (a[test]!=gold[test])).sum()),
                          "regressions":int((~correct & (a[test]==gold[test])).sum()),
                          "gain_vs_reference":delta.mean(),
                          "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}),flush=True)
    print(json.dumps({"development":int(dev.sum()),"evaluation":int(test.sum()),
                      "input_token_cap":MAX_INPUT_TOKENS,
                      "truncated_eval":{name:sum(rows[i]["truncated"] for i in test_rows) for name,rows in
                                        (("edge",edge),("excerpt",excerpt),("cloud_full",full))},
                      "full_cloud_accuracy":float((f[test]==gold[test]).mean())}),flush=True)
    edge_correct = (a[test]==gold[test]).astype(float)
    summarize("edge_only",np.zeros(test.sum(),dtype=bool),edge_correct)
    summarize("always_verify",np.ones(test.sum(),dtype=bool),edge_correct)
    summarize("fixed_confidence_095",confidence[test]<.95,edge_correct)
    for quota in (30,60):
        base = top(ranks["margin"],quota)
        base_correct = (np.where(base,routed[test],a[test])==gold[test]).astype(float)
        for name,rank in ranks.items():
            summarize(name,top(rank,quota),base_correct)
        for seed in range(5):
            summarize(f"random_{seed}",top(np.random.default_rng(seed).random(test.sum()),quota),base_correct)

if sys.argv[1] == "evaluate":
    evaluate()
else:
    score(sys.argv[1])

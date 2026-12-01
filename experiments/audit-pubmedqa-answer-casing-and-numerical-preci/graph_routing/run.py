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
    import urllib.request
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import numpy as np
    from collections import Counter

    endpoint = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/"
    pubdir = ROOT / "datasets/pubmedqa"
    pubdir.mkdir(parents=True, exist_ok=True)

    def download(filename, expected=None):
        target = pubdir / filename
        if target.is_file():
            raw = target.read_bytes()
        else:
            with urllib.request.urlopen(endpoint + filename, timeout=45) as response:
                raw = response.read(4_000_001)
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) > 4_000_000 or (expected and digest != expected):
            raise ValueError(f"Unexpected dataset bytes for {filename}")
        records = json.loads(raw)
        if not target.exists():
            target.write_bytes(raw)
        return records, digest

    records, corpus_hash = download(
        "ori_pqal.json", "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d")
    official, split_hash = download("test_ground_truth.json")
    if len(official) != 500 or any(records[key]["final_decision"] != gold for key, gold in official.items()):
        raise ValueError("PubMedQA test split does not match the expected 500 labels")
    print(json.dumps({"pubmedqa_sha256": corpus_hash, "split_sha256": split_hash,
                      "items": len(official), "gpu": torch.cuda.get_device_name()}), flush=True)
    classes = ("yes", "no", "maybe")
    import random

    sample = sorted(random.Random(762).sample(sorted(official), 100))
    gold = np.array([official[key] for key in sample])
    predictions = {}
    torch.set_num_threads(8)
    for size in ("1.5B", "3B"):
        name = f"Qwen/Qwen2.5-{size}-Instruct"
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        groups = [[tok.encode(" " + form, add_special_tokens=False)
                   for form in (label, label.capitalize())] for label in classes]
        if any(len(ids) != 1 for group in groups for ids in group):
            raise ValueError(f"Expected one token per case variant: {groups}")
        ids = [[tokens[0] for tokens in group] for group in groups]
        if len(set(sum(ids, []))) != 6:
            raise ValueError(f"Expected distinct case variants: {ids}")
        for precision, device, dtype in (
            ("fp16_gpu", "cuda", torch.float16),
            ("fp32_gpu" if size == "1.5B" else "fp32_cpu",
             "cuda" if size == "1.5B" else "cpu", torch.float32),
        ):
            model = AutoModelForCausalLM.from_pretrained(
                name, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa").eval().to(device)
            print(json.dumps({"size": size, "precision": precision, "token_ids": ids,
                              "revision": model.config._commit_hash}), flush=True)
            scores = []
            with torch.inference_mode():
                for index, key in enumerate(sample, 1):
                    item = records[key]
                    prompt = ("Abstract:\n" + "\n".join(item["CONTEXTS"]) + "\nQuestion: " + item["QUESTION"]
                              + "\nAnswer with exactly one word: yes, no, or maybe.")
                    chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                   tokenize=False, add_generation_prompt=True)
                    inputs = tok(chat + "Answer:", return_tensors="pt").to(device)
                    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                    scores.append(logits.float()[sum(ids, [])].reshape(3, 2).cpu().numpy())
                    if index % 25 == 0:
                        print(json.dumps({"size": size, "precision": precision, "evaluated": index}), flush=True)
            values = np.stack(scores)
            if not np.isfinite(values).all():
                print(json.dumps({"size": size, "precision": precision,
                                  "nonfinite_cases": int((~np.isfinite(values).all(axis=(1, 2))).sum())}), flush=True)
                raise ValueError("Nonfinite label scores")
            key = (size, precision)
            predictions[key] = {
                "lowercase": np.array(classes)[values[:, :, 0].argmax(axis=1)],
                "case_pooled": np.array(classes)[np.logaddexp(values[:, :, 0], values[:, :, 1]).argmax(axis=1)],
            }
            del model
            torch.cuda.empty_cache()

    def contrast(test, reference):
        delta = (test == gold).astype(int) - (reference == gold).astype(int)
        rng = np.random.default_rng(762)
        interval = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        return {"gain": float(delta.mean()), "paired_95ci": interval.tolist(),
                "prediction_disagreements": int((test != reference).sum())}

    with Path("pubmedqa-casing-precision.jsonl").open("w", encoding="utf-8") as output:
        for index, pmid in enumerate(sample):
            output.write(json.dumps({"pmid": pmid, "gold": gold[index], "predictions": {
                f"{size}/{precision}/{arm}": values[index]
                for (size, precision), arms in predictions.items() for arm, values in arms.items()}}) + "\n")
    for (size, precision), arms in predictions.items():
        for arm, values in arms.items():
            print(json.dumps({"size": size, "precision": precision, "arm": arm,
                              "accuracy": float((values == gold).mean()), "counts": Counter(values)}), flush=True)
        print(json.dumps({"size": size, "precision": precision, "contrast": "casing",
                          **contrast(arms["case_pooled"], arms["lowercase"])}), flush=True)
        if precision != "fp16_gpu":
            for arm, values in arms.items():
                print(json.dumps({"size": size, "precision": precision, "contrast": "precision", "arm": arm,
                                  **contrast(values, predictions[(size, "fp16_gpu")][arm])}), flush=True)


if __name__ == "__main__":
    main()

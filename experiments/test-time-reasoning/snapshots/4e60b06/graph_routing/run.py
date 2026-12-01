"""Screen scoring and routing on fresh MedMCQA examples."""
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
    import shutil
    import urllib.request
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import numpy as np

    from collections import defaultdict
    from urllib.parse import urlencode

    print(json.dumps({"ada_filesystem_free_bytes": shutil.disk_usage(ROOT).free}), flush=True)
    if shutil.which("quota"):
        try:
            subprocess.run(["quota", "-s"], check=False, timeout=5)
        except subprocess.TimeoutExpired:
            print("Quota lookup timed out", flush=True)
    directory = ROOT / "datasets" / "medmcqa"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for offset in (700, 1800, 2900, 4000):
        path = directory / f"validation-{offset}.json"
        if not path.is_file():
            query = urlencode({"dataset": "openlifescienceai/medmcqa", "config": "default",
                               "split": "validation", "offset": offset, "length": 100})
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query,
                                       timeout=45) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000 or len(json.loads(raw)["rows"]) != 100:
                raise ValueError("Unexpected validation shard")
            path.write_bytes(raw)
        raw = path.read_bytes()
        print(json.dumps({"offset": offset, "sha256": hashlib.sha256(raw).hexdigest()}), flush=True)
        rows.extend(entry["row"] for entry in json.loads(raw)["rows"])
    rows = [row for row in rows if row["choice_type"] == "single" and row["cop"] in range(4)
            and all(row.get("op" + c) for c in "abcd")]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate item identifiers")
    import random
    random.Random(312).shuffle(rows)
    rows = rows[:240]
    if len(rows) != 240:
        raise ValueError("Insufficient eligible confirmation items")
    split = 0
    gold = np.array([row["cop"] for row in rows])
    print(json.dumps({"development": [row["id"] for row in rows[:split]],
                      "evaluation": [row["id"] for row in rows[split:]],
                      "gpu": torch.cuda.get_device_name()}), flush=True)

    name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")

    def ids(labels):
        tokens = [tok.encode(" " + label, add_special_tokens=False) for label in labels]
        if any(len(label) != 1 for label in tokens):
            raise ValueError("Expected single-token labels")
        return [label[0] for label in tokens]

    letters = ids("ABCD")

    def encode(prompt, suffix=""):
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        return tok(chat + suffix, return_tensors="pt").to("cuda")

    def score(prompt, labels):
        inputs = encode(prompt, "Answer:")
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, labels].float()

    results, margins = defaultdict(list), []
    token_counts = []
    with torch.inference_mode(), Path("test-time-screen.jsonl").open("w") as output:
        for index, row in enumerate(rows):
            options = [row["op" + c] for c in "abcd"]
            task = row["question"] + "\n" + "\n".join(
                f"{label}: {option}" for label, option in zip("ABCD", options))
            direct = score(task + "\nChoose the correct option A-D.", letters)
            margin = direct.topk(2).values
            margins.append(float(margin[0] - margin[1]))
            rationale_input = encode(task + "\nBriefly compare the options using your medical knowledge.")
            generation = model.generate(**rationale_input, max_new_tokens=48,
                                        do_sample=False, pad_token_id=tok.eos_token_id)
            tail = generation[0, rationale_input.input_ids.shape[1]:]
            rationale = tok.decode(tail, skip_special_tokens=True)
            token_counts.append(len(tail))
            revised = score(task + "\nAnalysis to consider:\n" + rationale +
                            "\nChoose the correct option A-D.", letters)
            predictions = {"direct": int(direct.argmax()),
                           "rationale": int(revised.argmax())}
            values = {arm: int(answer == gold[index]) for arm, answer in predictions.items()}
            for arm, value in values.items():
                results[arm].append(value)
            output.write(json.dumps({"id": row["id"], "correct": values,
                                     "margin": margins[-1], "generated_tokens": len(tail)}) + "\n")
            if (index + 1) % 20 == 0:
                print(json.dumps({"evaluated": index + 1}), flush=True)

    base = np.array(results["direct"])
    quota = len(base) // 4
    for arm in ("rationale",):
        outcomes = np.array(results[arm])
        for policy, ranking in {
            "confidence": margins, "random": np.random.default_rng(391).random(len(base)),
            "oracle": base - outcomes,
        }.items():
            chosen = np.argsort(ranking, kind="stable")[:quota]
            routed = base.copy()
            routed[chosen] = outcomes[chosen]
            results[f"{arm}_{policy}"] = routed
    print(json.dumps({"items": len(base), "gated_calls": quota,
                      "mean_rationale_tokens": float(np.mean(token_counts))}), flush=True)
    for arm, values in results.items():
        delta = np.array(values) - base
        rng = np.random.default_rng(762)
        ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"arm": arm, "accuracy": float(np.mean(values)),
                          "gain_vs_direct": float(delta.mean()), "paired_95ci": ci.tolist()}), flush=True)
    delta = results["rationale_confidence"] - results["rationale_random"]
    rng = np.random.default_rng(762)
    ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
    print(json.dumps({"comparison": "confidence_vs_random_at_equal_quota", "gain": float(delta.mean()),
                      "paired_95ci": ci.tolist()}), flush=True)


if __name__ == "__main__":
    main()

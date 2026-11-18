"""Compare medical specialist checkpoints cached in Ada home."""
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
                            "TMPDIR": str(ROOT/"tmp"), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_XET": "1",
                            "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([str(ROOT/".venv-crossed/bin/python"), __file__, "--worker"], env=env, check=True)
        return
    import hashlib
    import re
    import shutil
    import urllib.request
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import numpy as np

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
    for offset in (300, 900, 1400, 1900, 2500, 3000, 3600):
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
    split = len(rows) * 2 // 3
    gold = np.array([row["cop"] for row in rows])
    print(json.dumps({"development": [row["id"] for row in rows[:split]],
                      "evaluation": [row["id"] for row in rows[split:]],
                      "gpu": torch.cuda.get_device_name()}), flush=True)

    cache = ROOT / "hf" / "hub"
    identifiers = {"1.5B": "Qwen/Qwen2.5-1.5B-Instruct", "3B": "Qwen/Qwen2.5-3B-Instruct",
                   "Instruct": "microsoft/MediPhi-Instruct", "MedWiki": "microsoft/MediPhi-MedWiki"}
    revisions = {"Instruct": "8a52461577949784b8c447d557fa6b98a7d272df",
                 "MedWiki": "443ca866ff871a46e894bbc6f3f7ec2c76ce3ac5"}
    checkpoints = {name: snapshot_download(identifiers[name], revision=revision,
                                           cache_dir=cache, local_files_only=True)
                   for name, revision in revisions.items()}
    results, margins, activations = {}, {}, {}
    for size, ident in identifiers.items():
        location = checkpoints.get(size, ident)
        tok = AutoTokenizer.from_pretrained(location, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            location, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation="eager").eval().to("cuda")
        ids = [tok.encode(" " + char, add_special_tokens=False) for char in "ABCD"]
        if any(len(label) != 1 for label in ids):
            ids = [tok.encode(char, add_special_tokens=False) for char in "ABCD"]
        if any(len(label) != 1 for label in ids):
            raise ValueError("Expected single-token labels")
        ids = [label[0] for label in ids]
        print(json.dumps({"model": ident, "checkpoint": str(location), "answer_token_ids": ids}), flush=True)

        def prefix(prompt):
            return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True) + "Answer:"

        def letters(row, order):
            options = "\n".join(f"{label}: {row['op' + option]}" for label, option in zip("ABCD", order))
            prompt = prefix(row["question"] + "\n" + options + "\nChoose the correct option A-D.")
            inputs = tok(prompt, return_tensors="pt").to("cuda")
            states = model.model(**inputs, use_cache=False, output_hidden_states=size == "MedWiki")
            hidden = states.last_hidden_state[0, -1]
            if size == "MedWiki":
                for key, vector in (("early", states.hidden_states[len(model.model.layers) // 3][0, -1]),
                                    ("late", hidden)):
                    activations.setdefault(key, []).append(vector.float().cpu().numpy())
            logits = model.lm_head(hidden)[ids]
            return logits.float().cpu().numpy()[[order.index(c) for c in "abcd"]]

        values = []
        with torch.inference_mode():
            for index, row in enumerate(rows, 1):
                values.append(letters(row, "abcd"))
                if index % 100 == 0:
                    print(json.dumps({"model": size, "evaluated": index}), flush=True)
        del model
        torch.cuda.empty_cache()
        scores = np.array(values)
        results[size] = (scores.argmax(1) == gold).astype(int)
        margins[size] = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1).ravel()
        print(json.dumps({"model": size, "dev_accuracy": float(results[size][:split].mean()),
                          "test_accuracy": float(results[size][split:].mean())}), flush=True)

    base = "MedWiki"
    alternatives = [name for name in identifiers if name != base]
    targets = np.column_stack([results[name] - results[base] for name in alternatives])
    error = 1 - results[base]
    baseline = results[base][split:]
    margins_base = margins[base]
    quota = len(baseline) // 4
    fixed_alt = int(np.argmax(targets[:split].mean(0)))

    def scaled(features):
        features = np.asarray(features, dtype=np.float64)
        development = features[:split]
        return (features - development.mean(0)) / np.maximum(development.std(0), .01)

    def ridge(features, labels):
        features = scaled(features)
        x = features[:split]
        width = x.shape[1]
        mean = labels[:split].mean(0)
        dual = np.linalg.solve(x @ x.T / width + np.eye(len(x)), labels[:split] - mean)
        return mean + (features[split:] @ x.T / width) @ dual

    def auc(score):
        positive = score[error[split:] == 1][:, None]
        negative = score[error[split:] == 0][None, :]
        return float(np.mean((positive > negative) + .5 * (positive == negative)))

    scores = {}
    for key, values in (("margin", margins_base[:, None]), *activations.items()):
        error_score = ridge(values, error)
        print(json.dumps({"probe": key, "error_auroc": auc(error_score)}), flush=True)
        scores[key + "_error"] = error_score, np.full(len(baseline), fixed_alt)
        gain = ridge(values, targets)
        scores[key + "_gain"] = gain.max(1), gain.argmax(1)

    torch.manual_seed(603)
    torch.set_num_threads(2)
    x = torch.tensor(scaled(activations["early"]), dtype=torch.float32)
    y = torch.tensor(targets[:split], dtype=torch.float32)
    head = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 24), torch.nn.GELU(),
                               torch.nn.Linear(24, len(alternatives)))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.1)
    for _ in range(30):
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(head(x[:split]), y).backward()
        optimizer.step()
    with torch.no_grad():
        estimates = head(x[split:]).numpy()
    scores["early_mlp_gain"] = estimates.max(1), estimates.argmax(1)
    scores["confidence"] = -margins_base[split:], np.full(len(baseline), fixed_alt)
    rng = np.random.default_rng(391)
    scores["random"] = rng.random(len(baseline)), np.full(len(baseline), fixed_alt)
    scores["oracle"] = targets[split:].max(1), targets[split:].argmax(1)

    with Path("probe-data.npz").open("wb") as file:
        np.savez_compressed(file, early=np.asarray(activations["early"], dtype=np.float16),
                            late=np.asarray(activations["late"], dtype=np.float16), margins=margins_base,
                            targets=targets, error=error, split=split)
    answers = {}
    effects = targets[split:]
    for name, (score, choice) in scores.items():
        selected = np.argsort(-score, kind="stable")[:quota]
        outcome = baseline.copy()
        outcome[selected] += effects[selected, choice[selected]]
        answers[name] = outcome
    print(json.dumps({"baseline": base, "baseline_accuracy": float(baseline.mean()),
                      "fixed_alternative": alternatives[fixed_alt], "quota": quota,
                      "train": split, "test": len(baseline), "probe_layer_fraction": "one-third and final",
                      "early_execution": "offline replay, no measured early-exit speedup"}), flush=True)
    for name, outcome in answers.items():
        comparisons = {}
        for ref, reference in (("fixed_model", baseline), ("confidence", answers["confidence"])):
            delta = outcome - reference
            rng = np.random.default_rng(762)
            ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(1), [.025, .975])
            comparisons[ref] = {"gain": float(delta.mean()), "paired_95ci": ci.tolist()}
        print(json.dumps({"policy": name, "accuracy": float(outcome.mean()),
                          "comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    main()

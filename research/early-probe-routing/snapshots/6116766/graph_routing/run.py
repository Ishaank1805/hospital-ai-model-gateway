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
                            "TMPDIR": str(ROOT/"tmp"), "HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_XET": "1",
                            "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([str(ROOT/".venv-crossed/bin/python"), __file__, "--worker"], env=env, check=True)
        return
    import hashlib
    import re
    import shutil
    import urllib.request
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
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
    for offset in (100, 1200, 2300, 3400):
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
    split = len(rows) // 2
    gold = np.array([row["cop"] for row in rows])
    print(json.dumps({"development": [row["id"] for row in rows[:split]],
                      "evaluation": [row["id"] for row in rows[split:]],
                      "gpu": torch.cuda.get_device_name()}), flush=True)

    cache = ROOT / "hf" / "hub"
    identifiers = {"1.5B": "Qwen/Qwen2.5-1.5B-Instruct", "3B": "Qwen/Qwen2.5-3B-Instruct",
                   "Instruct": "microsoft/MediPhi-Instruct", "MedWiki": "microsoft/MediPhi-MedWiki"}
    checkpoints = {}
    for name in ("Instruct", "MedWiki"):
        ident = identifiers[name]
        try:
            checkpoints[name] = snapshot_download(ident, cache_dir=cache, local_files_only=True)
            if len(list(Path(checkpoints[name]).glob("*.safetensors"))) < 2:
                del checkpoints[name]
        except (FileNotFoundError, LocalEntryNotFoundError):
            pass
        if name in checkpoints:
            continue
        free = shutil.disk_usage(ROOT).free
        if free < 9_000_000_000:
            print(json.dumps({"model": ident, "skip": "insufficient home filesystem space",
                              "free_bytes": free, "required_bytes": 9_000_000_000}), flush=True)
            continue
        info = HfApi().model_info(ident)
        print(json.dumps({"model": ident, "revision": info.sha, "home_free_bytes": free,
                          "download": "starting"}), flush=True)
        checkpoints[name] = snapshot_download(
            ident, revision=info.sha, cache_dir=cache, max_workers=2,
            allow_patterns=["*.safetensors", "*.json", "tokenizer.model"])
    results, margins = {}, {}
    for size, ident in identifiers.items():
        if size in ("Instruct", "MedWiki") and size not in checkpoints:
            continue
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
            hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
            logits = model.lm_head(hidden)[ids]
            return logits.float().cpu().numpy()[[order.index(c) for c in "abcd"]]

        def text_scores(row):
            options = [str(row["op" + c]).strip() for c in "abcd"]
            prompt = prefix(row["question"] + "\nOptions:\n" + "\n".join(options)
                            + "\nRespond with the exact text of the correct option.")
            context = tok(prompt, return_tensors="pt").input_ids.to("cuda")
            scores = []
            for option in options:
                tail = tok(" " + option, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
                if tail.shape[1] == 0:
                    scores.append(float("-inf"))
                    continue
                hidden = model.model(torch.cat((context, tail), dim=1), use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[0, -tail.shape[1]-1:-1]).float()
                score = logits.log_softmax(-1).gather(-1, tail.T).mean()
                scores.append(float(score))
            return np.array(scores)

        values = defaultdict(list)
        with torch.inference_mode():
            for index, row in enumerate(rows, 1):
                first = letters(row, "abcd")
                values["letters"].append(first)
                values["rotated"].append(letters(row, "bcda"))
                values["literal"].append(text_scores(row))
                if index % 100 == 0:
                    print(json.dumps({"model": size, "evaluated": index}), flush=True)
        del model
        torch.cuda.empty_cache()
        values = {name: np.array(scores) for name, scores in values.items()}
        for name, scores in values.items():
            correct = scores.argmax(1) == gold
            print(json.dumps({"model": size, "format": name, "dev_accuracy": float(correct[:split].mean()),
                              "test_accuracy": float(correct[split:].mean())}), flush=True)
        chosen = max(values, key=lambda name: float((values[name].argmax(1) == gold)[:split].mean()))
        scores = values[chosen]
        results[size] = (scores.argmax(1) == gold).astype(int)
        margins[size] = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1).ravel()
        print(json.dumps({"model": size, "selected_format": chosen}), flush=True)

    base_name = max(results, key=lambda name: results[name][:split].mean())
    other_name = max((name for name in results if name != base_name),
                     key=lambda name: results[name][:split].mean())
    pairs = [("overall", base_name, other_name)]
    if {"Instruct", "MedWiki"} <= results.keys():
        first, second = sorted(("Instruct", "MedWiki"), key=lambda key: results[key][:split].mean(), reverse=True)
        pairs.append(("mediphi_only", first, second))
    for comparison, base_name, other_name in pairs:
        base, alt = results[base_name], results[other_name]
        gain = alt - base
        subjects = np.array([row["subject_name"] or "unknown" for row in rows])
        groups = {subject: gain[:split][subjects[:split] == subject] for subject in set(subjects[:split])}
        overall = gain[:split].mean()
        scores = np.array([(group.sum() + 10 * overall) / (len(group) + 10)
                           if (group := groups.get(subject)) is not None else overall for subject in subjects[split:]])
        words = [set(re.findall(r"[a-z]+", row["question"].lower())) for row in rows]
        neighbor_scores = []
        for query in words[split:]:
            candidates = sorted(range(split), key=lambda i: len(query & words[i]) /
                                max(1, len(query | words[i])), reverse=True)[:10]
            neighbor_scores.append(float((gain[candidates].sum() + 5 * overall) / 15))
        quota = len(base[split:]) // 4
        print(json.dumps({"comparison": comparison, "base": base_name, "alternative": other_name, "quota": quota,
                          "best_fixed_dev_accuracy": float(base[:split].mean()),
                          "best_fixed_test_accuracy": float(base[split:].mean())}), flush=True)
        for name, ranking in {"subject": scores, "lexical_neighbors": np.array(neighbor_scores), "confidence": -margins[base_name][split:],
                              "random": np.random.default_rng(391).random(len(scores)),
                              "oracle": gain[split:]}.items():
            chosen = np.argsort(-ranking, kind="stable")[:quota]
            delta = np.zeros(len(scores), dtype=int)
            delta[chosen] = gain[split:][chosen]
            rng = np.random.default_rng(762)
            ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
            print(json.dumps({"comparison": comparison, "policy": name, "accuracy": float((base[split:] + delta).mean()),
                              "gain_vs_best_fixed": float(delta.mean()), "paired_95ci": ci.tolist()}), flush=True)


if __name__ == "__main__":
    main()

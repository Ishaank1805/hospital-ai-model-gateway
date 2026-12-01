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
    import random
    import urllib.request
    import zipfile
    from collections import defaultdict

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = ROOT / "datasets" / "nli4ct"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "training_data.zip"
    if not path.exists():
        url = "https://raw.githubusercontent.com/ai-systems/nli4ct/main/training_data.zip"
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read(30_000_001)
        if len(raw) > 30_000_000 or not raw.startswith(b"PK"):
            raise ValueError("Unexpected NLI4CT archive")
        path.write_bytes(raw)
    with zipfile.ZipFile(path) as archive:
        names = {Path(key).name: key for key in archive.namelist() if not key.endswith("/")
                 and "__MACOSX" not in key}
        split = json.loads(archive.read(names["dev.json"]))
        examples = []
        for item_id, item in split.items():
            if item.get("Type") != "Single":
                continue
            trial = item["Primary_id"]
            report = json.loads(archive.read(names[trial + ".json"]))
            lines = report[item["Section_id"]]
            gold = set(item["Primary_evidence_index"])
            if gold and max(gold) < len(lines) and len(lines) >= 2 * len(gold):
                examples.append((item_id, trial, item, lines, gold))
    random.Random(512).shuffle(examples)
    examples = examples[:80]
    print(json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "split": "dev",
                      "items": [item[0] for item in examples], "gpu": torch.cuda.get_device_name()}), flush=True)

    name = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
    ids = [tok.encode(" " + char, add_special_tokens=False) for char in "AB"]
    if any(len(tokens) != 1 for tokens in ids):
        raise ValueError("Expected single-token choices")
    label_ids = [tokens[0] for tokens in ids]

    def batch_scores(prompts):
        text = [tok.apply_chat_template([{"role": "user", "content": prompt}],
                                        tokenize=False, add_generation_prompt=True) + "Answer:"
                for prompt in prompts]
        inputs = tok(text, return_tensors="pt", padding=True).to("cuda")
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, label_ids].float().cpu().numpy()

    scores = defaultdict(list)
    length_gaps = []
    trials = []
    with torch.inference_mode(), Path("nli4ct-grounding.jsonl").open("w") as out:
        for item_id, trial, item, lines, gold in examples:
            statement = item["Statement"]
            truth = ("Entailment", "Contradiction").index(item["Label"])
            lengths = [len(tok.encode(line, add_special_tokens=False)) for line in lines]
            control_pool = set(range(len(lines))) - gold
            removed = set()
            for i in sorted(gold, key=lambda j: (-lengths[j], j)):
                pick = min(control_pool, key=lambda j: (abs(lengths[j] - lengths[i]), abs(j - i), j))
                removed.add(pick)
                control_pool.remove(pick)
            length_gaps.append(sum(lengths[i] for i in removed) - sum(lengths[i] for i in gold))
            contexts = {"claim_only": [], "full_section": list(range(len(lines))),
                        "gold_removed": [i for i in range(len(lines)) if i not in gold],
                        "control_removed": [i for i in range(len(lines)) if i not in removed]}
            predictions = {}
            for arm, indices in contexts.items():
                context = "\n".join(lines[i] for i in indices)
                prompt = (f"Trial report:\n{context}\nClaim: {statement}\n"
                          "Classify the claim relative to the trial report. A: entailed B: contradicted")
                predicted = int(batch_scores([prompt])[0].argmax())
                predictions[arm] = predicted
                scores[arm].append(int(predicted == truth))
            trials.append(trial)
            out.write(json.dumps({"id": item_id, "trial": trial, "gold_lines": sorted(gold),
                                  "control_lines": sorted(removed), "token_gap": length_gaps[-1],
                                  "prediction": predictions, "label": truth}) + "\n")
    print(json.dumps({"items": len(examples), "trials": len(set(trials)),
                      "mean_token_gap": float(np.mean(length_gaps)),
                      "mean_absolute_token_gap": float(np.mean(np.abs(length_gaps)))}), flush=True)
    for arm, values in scores.items():
        print(json.dumps({"arm": arm, "accuracy": float(np.mean(values))}), flush=True)
    for arm, base in (("full_section", "claim_only"), ("full_section", "gold_removed"),
                      ("full_section", "control_removed"), ("control_removed", "gold_removed")):
        delta = np.array(scores[arm]) - np.array(scores[base])
        groups = [delta[np.array(trials) == trial] for trial in sorted(set(trials))]
        counts = np.array([(len(group), group.sum()) for group in groups])
        rng = np.random.default_rng(762)
        samples = counts[rng.integers(len(counts), size=(4000, len(counts)))].sum(1)
        ci = np.quantile(samples[:, 1] / samples[:, 0], [.025, .975])
        print(json.dumps({"arm": arm, "baseline": base, "gain": float(delta.mean()),
                          "trial_bootstrap_95ci": ci.tolist()}), flush=True)


if __name__ == "__main__":
    main()

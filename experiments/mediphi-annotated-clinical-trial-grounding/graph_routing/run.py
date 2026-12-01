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
    import re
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
            if gold and max(gold) < len(lines) and len(lines) > len(gold):
                examples.append((item_id, trial, item, lines, gold))
    random.Random(512).shuffle(examples)
    examples = examples[:80]
    print(json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "split": "dev",
                      "items": [item[0] for item in examples], "gpu": torch.cuda.get_device_name()}), flush=True)

    workers = (
        ("microsoft/MediPhi-Instruct", "8a52461577949784b8c447d557fa6b98a7d272df"),
        ("microsoft/MediPhi-MedWiki", "443ca866ff871a46e894bbc6f3f7ec2c76ce3ac5"),
    )
    for name, revision in workers:
        tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, local_files_only=True, torch_dtype=torch.float16, attn_implementation="eager").eval().to("cuda")
        print(json.dumps({"model": name, "revision": model.config._commit_hash}), flush=True)
        ids = [tok.encode(" " + char, add_special_tokens=False) for char in "AB"]
        if any(len(tokens) != 1 for tokens in ids):
            ids = [tok.encode(char, add_special_tokens=False) for char in "AB"]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("Expected single-token choices")
        label_ids = [tokens[0] for tokens in ids]
        print(json.dumps({"model": name, "answer_token_ids": label_ids}), flush=True)

        def batch_scores(prompts):
            text = [tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True) + "Answer:"
                    for prompt in prompts]
            inputs = tok(text, return_tensors="pt", padding=True).to("cuda")
            hidden = model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
            return model.lm_head(hidden)[:, label_ids].float().cpu().numpy()

        def words(text):
            return set(re.findall(r"[a-z0-9]+", text.lower()))

        scores, citation = defaultdict(list), defaultdict(list)
        trials = []
        matched_deltas = defaultdict(list)
        with torch.inference_mode(), Path(f"nli4ct-grounding-{name.split(chr(47))[-1]}.jsonl").open("w") as out:
            for item_id, trial, item, lines, gold in examples:
                statement = item["Statement"]
                truth = ("Entailment", "Contradiction").index(item["Label"])
                candidates = sorted(range(len(lines)), key=lambda i: len(words(statement) & words(lines[i])),
                                    reverse=True)[:24]
                prompts = [f"Claim: {statement}\nTrial report line: {lines[i]}\n"
                           "Does this line directly support or contradict the claim? A: yes B: no" for i in candidates]
                logits = np.concatenate([batch_scores(prompts[i:i+4]) for i in range(0, len(prompts), 4)])
                selected = sorted(candidates[np.int64(i)] for i in np.argsort(-(logits[:, 0]-logits[:, 1]))[:3])
                lexical = sorted(candidates[:3])
                contexts = {"claim_only": [], "full_section": list(range(len(lines))), "gold": sorted(gold),
                            "gold_removed": [i for i in range(len(lines)) if i not in gold],
                            "lexical": lexical, "learned": selected}
                predictions = {}
                for arm, indices in contexts.items():
                    context = "\n".join(lines[i] for i in indices)
                    prompt = (f"Trial report:\n{context}\nClaim: {statement}\n"
                              "Classify the claim relative to the trial report. A: entailed B: contradicted")
                    predicted = int(batch_scores([prompt])[0].argmax())
                    predictions[arm] = predicted
                    scores[arm].append(int(predicted == truth))
                if len(lines) >= 2 * len(gold):
                    lengths = [len(tok.encode(line, add_special_tokens=False)) for line in lines]
                    available = set(range(len(lines))) - gold
                    removed = set()
                    for i in sorted(gold, key=lambda j: (-lengths[j], j)):
                        pick = min(available, key=lambda j: (abs(lengths[j] - lengths[i]), abs(j - i), j))
                        available.remove(pick)
                        removed.add(pick)
                    context = "\n".join(line for i, line in enumerate(lines) if i not in removed)
                    prompt = (f"Trial report:\n{context}\nClaim: {statement}\n"
                              "Classify the claim relative to the trial report. A: entailed B: contradicted")
                    control = int(batch_scores([prompt])[0].argmax())
                    matched_deltas[trial].append(int(control == truth) - int(predictions["gold_removed"] == truth))
                    predictions["control_removed"] = control
                for arm, indices in (("lexical", lexical), ("learned", selected)):
                    overlap = len(set(indices) & gold)
                    citation[arm].append((overlap / len(indices), overlap / len(gold),
                                          int(predictions[arm] == truth and gold.issubset(indices))))
                trials.append(trial)
                out.write(json.dumps({"id": item_id, "trial": trial, "gold_lines": sorted(gold),
                                      "selected_lines": selected, "lexical_lines": lexical,
                                      "prediction": predictions, "label": truth}) + "\n")
        print(json.dumps({"items": len(examples), "trials": len(set(trials))}), flush=True)
        for arm, values in scores.items():
            print(json.dumps({"model": name, "arm": arm, "accuracy": float(np.mean(values))}), flush=True)
        for arm, values in citation.items():
            precision, recall, joint = np.mean(values, axis=0)
            print(json.dumps({"model": name, "arm": arm, "evidence_precision": precision, "evidence_recall": recall,
                              "correct_with_all_annotated_lines": joint}), flush=True)
        for arm, base in (("full_section", "claim_only"), ("full_section", "gold_removed"),
                          ("learned", "lexical"), ("learned", "full_section")):
            delta = np.array(scores[arm]) - np.array(scores[base])
            groups = [delta[np.array(trials) == trial] for trial in sorted(set(trials))]
            counts = np.array([(len(group), group.sum()) for group in groups])
            rng = np.random.default_rng(762)
            samples = counts[rng.integers(len(counts), size=(4000, len(counts)))].sum(1)
            ci = np.quantile(samples[:, 1] / samples[:, 0], [.025, .975])
            print(json.dumps({"model": name, "arm": arm, "baseline": base, "gain": float(delta.mean()),
                              "trial_bootstrap_95ci": ci.tolist()}), flush=True)

        counts = np.array([(len(group), sum(group)) for group in matched_deltas.values()])
        rng = np.random.default_rng(762)
        samples = counts[rng.integers(len(counts), size=(4000, len(counts)))].sum(1)
        print(json.dumps({"model": name, "comparison": "control_removed_vs_gold_removed",
                          "items": int(counts[:, 0].sum()), "gain": float(counts[:, 1].sum() / counts[:, 0].sum()),
                          "trial_bootstrap_95ci": np.quantile(samples[:, 1] / samples[:, 0], [.025, .975]).tolist()}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

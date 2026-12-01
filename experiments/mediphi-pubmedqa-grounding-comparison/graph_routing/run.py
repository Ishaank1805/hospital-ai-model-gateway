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
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import numpy as np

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
    selected = random.Random(682).sample(sorted(official), 120)
    abstracts = {key: " ".join(item["CONTEXTS"]).split() for key, item in records.items()}
    development = [key for key in sorted(records) if key not in official]
    print(json.dumps({"pubmedqa_sha256": corpus_hash, "split_sha256": split_hash,
                      "items": selected, "gpu": torch.cuda.get_device_name(),
                      "study": "exploratory subset of previously examined official test split"}), flush=True)

    workers = (
        ("microsoft/MediPhi-Instruct", "8a52461577949784b8c447d557fa6b98a7d272df"),
        ("microsoft/MediPhi-MedWiki", "443ca866ff871a46e894bbc6f3f7ec2c76ce3ac5"),
    )
    for name, revision in workers:
        tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, local_files_only=True, torch_dtype=torch.float16, attn_implementation="eager").eval().to("cuda")
        print(json.dumps({"model": name, "revision": model.config._commit_hash}), flush=True)

        def choose(prompt, labels):
            ids = [tok.encode(" " + label, add_special_tokens=False) for label in labels]
            if any(len(item) != 1 for item in ids):
                ids = [tok.encode(label, add_special_tokens=False) for label in labels]
            if any(len(item) != 1 for item in ids):
                raise ValueError("Expected single-token choices")
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
            hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
            logits = model.lm_head(hidden)[[item[0] for item in ids]]
            return int(logits.argmax())

        print(json.dumps({"model": name, "answer_token_ids": [tok.encode(label, add_special_tokens=False) for label in "ABCD"]}), flush=True)
        classes = ("yes", "no", "maybe")
        arms = {arm: [] for arm in ("question_only", "other_study", "correct_study", "quote_first",
                                    "selected_quote_removed")}
        selective = {arm: [] for arm in ("other_study", "correct_study", "quote_first",
                                         "selected_quote_removed")}

        def answer(question, abstract, abstain):
            instruction = "Answer the research question using the supplied study evidence."
            if not abstract:
                instruction = "Answer the biomedical research question."
            options = "\nA: yes\nB: no\nC: maybe (the study reports an uncertain or mixed conclusion)"
            if abstain:
                instruction += " Choose D if the supplied evidence cannot answer this question."
                options += "\nD: insufficient relevant evidence"
            return choose(f"{instruction}\nStudy evidence:\n{abstract}\nQuestion: {question}{options}",
                          "ABCD" if abstain else "ABC")

        with torch.inference_mode(), Path(f"literature-grounding-{name.split(chr(47))[-1]}.jsonl").open("w") as file:
            for index, key in enumerate(selected):
                question = records[key]["QUESTION"]
                gold = classes.index(official[key])
                words = abstracts[key][:500]
                candidates = [other for other in development if len(abstracts[other]) >= len(words)]
                donor = random.Random(713 + index).choice(candidates)
                # Contiguous, nonoverlapping spans from the original abstract.
                chunks = [" ".join(words[start:start + 65]) for start in range(0, len(words), 65)]
                labels = "ABCDEFGH"[:len(chunks)]
                numbered = "\n".join(f"{label}: {chunk}" for label, chunk in zip(labels, chunks))
                choice = choose("Select the single passage containing the strongest direct evidence "
                                f"for answering this research question.\nQuestion: {question}\n{numbered}", labels)
                evidence = {"question_only": "", "other_study": " ".join(abstracts[donor][:len(words)]),
                            "correct_study": " ".join(words), "quote_first": chunks[choice],
                            "selected_quote_removed": " ".join(chunk for i, chunk in enumerate(chunks) if i != choice)}
                predictions = {arm: answer(question, context, False) for arm, context in evidence.items()}
                abstention = {arm: answer(question, evidence[arm], True) for arm in selective}
                for arm, value in predictions.items():
                    arms[arm].append(int(value == gold))
                for arm, value in abstention.items():
                    selective[arm].append((value, gold))
                file.write(json.dumps({"pmid": key, "donor_pmid": donor, "chosen_span": choice,
                                       "span_words": [choice * 65, choice * 65 + len(chunks[choice].split())],
                                       "predictions": predictions, "with_abstention": abstention}) + "\n")
                if (index + 1) % 30 == 0:
                    print(json.dumps({"evaluated": index + 1}), flush=True)
        for arm, values in arms.items():
            print(json.dumps({"model": name, "arm": arm, "accuracy": float(np.mean(values))}), flush=True)
        for arm, predicted in selective.items():
            answered = [(value, gold) for value, gold in predicted if value != 3]
            print(json.dumps({"model": name, "arm": arm, "coverage": len(answered) / len(predicted),
                              "correct_per_question": sum(value == gold for value, gold in answered) / len(predicted),
                              "accuracy_when_answered": (sum(value == gold for value, gold in answered) /
                                                         len(answered) if answered else None)}), flush=True)
        for arm, baseline in (("correct_study", "question_only"), ("correct_study", "other_study"),
                              ("quote_first", "correct_study"), ("quote_first", "selected_quote_removed")):
            delta = np.array(arms[arm]) - np.array(arms[baseline])
            rng = np.random.default_rng(762)
            ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(1), [.025, .975])
            print(json.dumps({"model": name, "arm": arm, "baseline": baseline, "gain": float(delta.mean()),
                              "paired_95ci": ci.tolist()}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

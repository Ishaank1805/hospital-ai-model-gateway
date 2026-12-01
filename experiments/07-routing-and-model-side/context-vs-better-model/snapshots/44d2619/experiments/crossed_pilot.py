"""Compare two Qwen readers on the same evidence intervention."""
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from longhealth_headroom import DIGEST, URL, paired_gain

CANDIDATES = ("A", "B", "C", "D", "E")
WIDTH = 96
READERS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
CONDITIONS = ("base", "control", "evidence")


def vocabulary(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def patient_cases(patient, chart):
    documents = {}
    for source, text in chart["texts"].items():
        documents[source] = list(re.finditer(r"\S+", text))
    for question in chart["questions"]:
        options = [question[f"answer_{label.lower()}"] for label in CANDIDATES]
        if options.count(question["correct"]) != 1:
            continue
        query = vocabulary(question["question"] + " " + " ".join(options))
        ranked = []
        evidence = []
        for source, words in documents.items():
            location = question.get("answer_location", {}).get(source, {})
            spans = [(a * len(chart["texts"][source]), b * len(chart["texts"][source]))
                     for a, b in zip(location.get("start", []), location.get("end", []))]
            for offset in range(0, len(words), WIDTH):
                window = words[offset:offset + WIDTH]
                start, end = window[0].start(), window[-1].end()
                text = chart["texts"][source][start:end]
                overlap = sum(max(0, min(end, b) - max(start, a)) for a, b in spans)
                score = len(query & vocabulary(text))
                if overlap and len(window) == WIDTH:
                    evidence.append((overlap, score, source, offset, text))
                elif not overlap and len(window) == WIDTH:
                    ranked.append((score, source, offset, text))
        if not evidence or len(ranked) < 3:
            continue
        ranked.sort(reverse=True)
        base = "\n\n".join(f"[{row[1]}] {row[3]}" for row in ranked[:2])
        control = ranked[2]
        decisive = max(evidence)
        assert len(control[3].split()) == len(decisive[4].split()) == WIDTH
        yield {
            "id": f"{patient}:{question['No']}",
            "patient": patient,
            "question": question["question"],
            "options": options,
            "gold": CANDIDATES[options.index(question["correct"])],
            "base": base,
            "control": f"{base}\n\n[{control[1]}] {control[3]}",
            "evidence": f"{base}\n\n[{decisive[2]}] {decisive[4]}",
        }


def score_comparisons(cases, outputs):
    contrasts = {
        "small_evidence_vs_control": ((0, "evidence"), (0, "control")),
        "large_evidence_vs_control": ((1, "evidence"), (1, "control")),
        "reader_swap_same_excerpt": ((1, "base"), (0, "base")),
    }
    for name, (after, before) in contrasts.items():
        grouped = {}
        differences = []
        for case, new, old in zip(cases, outputs[after], outputs[before]):
            delta = int(new == case["gold"]) - int(old == case["gold"])
            differences.append(delta)
            grouped.setdefault(case["patient"], []).append(delta)
        print(json.dumps({"contrast": name, "rescues": differences.count(1),
                          "regressions": differences.count(-1),
                          **paired_gain(list(grouped.values()))}), flush=True)
    grouped = {}
    joint_rescues = {"evidence_only": 0, "swap_only": 0, "both": 0, "neither": 0}
    for i, case in enumerate(cases):
        gold = case["gold"]
        correct = {axis: values[i] == gold for axis, values in outputs.items()}
        interaction = (int(correct[1, "evidence"]) - int(correct[1, "control"])
                       - int(correct[0, "evidence"]) + int(correct[0, "control"]))
        grouped.setdefault(case["patient"], []).append(interaction)
        if not correct[0, "base"]:
            pattern = (correct[0, "evidence"], correct[1, "base"])
            joint_rescues[{(True, False): "evidence_only", (False, True): "swap_only",
                           (True, True): "both", (False, False): "neither"}[pattern]] += 1
    print(json.dumps({"contrast": "reader_by_evidence_interaction", **paired_gain(list(grouped.values())),
                      "rescue_overlap_among_small_base_errors": joint_rescues}), flush=True)


def infer(cases, output_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The factorial pilot needs a CUDA device")
    outputs = {}
    for index, reader in enumerate(READERS):
        tokenizer = AutoTokenizer.from_pretrained(reader, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(reader, torch_dtype=torch.float16).to("cuda").eval()
        label_tokens = [tokenizer.encode(f" {label}", add_special_tokens=False) for label in CANDIDATES]
        if any(len(tokens) != 1 for tokens in label_tokens):
            raise ValueError(f"Expected single-token labels for {reader}")
        token_ids = [tokens[0] for tokens in label_tokens]
        print(json.dumps({"reader": reader, "revision": model.config._commit_hash}), flush=True)
        for condition in CONDITIONS:
            predictions = []
            for start in range(0, len(cases), 8):
                prompts = []
                for case in cases[start:start + 8]:
                    options = "\n".join(f"{letter}. {text}" for letter, text in zip(CANDIDATES, case["options"]))
                    messages = [{"role": "user", "content":
                                 f"Use the chart excerpts to choose exactly one answer.\n\n{case[condition]}"
                                 f"\n\n{case['question']}\n{options}"}]
                    prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                                   + "Answer:")
                inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, token_ids]
                predictions.extend(CANDIDATES[i] for i in scores.argmax(dim=1).tolist())
            outputs[index, condition] = predictions
            print(json.dumps({"reader": reader, "condition": condition,
                              "accuracy": sum(a == c["gold"] for a, c in zip(predictions, cases)) / len(cases)}),
                  flush=True)
        del model
        torch.cuda.empty_cache()
    with output_path.open("w") as out:
        for i, case in enumerate(cases):
            predictions = {f"{READERS[index]}:{condition}": values[i]
                           for (index, condition), values in outputs.items()}
            out.write(json.dumps({"id": case["id"], "gold": case["gold"], "predictions": predictions}) + "\n")
    score_comparisons(cases, outputs)


def main():
    project = Path.home() / "tah"
    if not Path.cwd().resolve().is_relative_to(project.resolve()):
        raise RuntimeError("Run this study from the Ada project directory")
    if "--infer" in sys.argv:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError("LongHealth benchmark checksum mismatch")
        cases = list(itertools.chain.from_iterable(
            itertools.islice(patient_cases(patient, chart), 5) for patient, chart in sorted(json.loads(data).items())
        ))
        if not cases:
            raise ValueError("No eligible question has a full annotated window and matched control")
        print(json.dumps({"items": len(cases), "patients": len({case["patient"] for case in cases}),
                          "additional_words": WIDTH, "readers": READERS, "study": "oracle passage factorial pilot"}), flush=True)
        infer(cases, Path("crossed-predictions.jsonl"))
        return
    temp = project / "tmp"
    temp.mkdir(exist_ok=True)
    env = os.environ | {"TMPDIR": str(temp), "HF_HOME": str(project / "hf"), "XDG_CACHE_HOME": str(project / "cache"),
                        "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    venv = project / ".venv-crossed"
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, env=env)
    subprocess.run([str(python), "-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cu124",
                    "torch==2.6.0"], check=True, env=env)
    subprocess.run([str(python), "-m", "pip", "install", "transformers==4.51.3"], check=True, env=env)
    subprocess.run([str(python), str(Path(__file__).resolve()), "--infer"], check=True, env=env)


if __name__ == "__main__":
    main()

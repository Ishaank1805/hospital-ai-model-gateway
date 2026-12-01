"""Produce paired routing outcomes from LongHealth without using gold evidence."""
import hashlib
import json
import math
import re
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path

from crossed_pilot import CANDIDATES, READERS, WIDTH, paired_gain, vocabulary
from evaluate_router import evaluate
from longhealth_headroom import DIGEST, URL


def make_cases(benchmark, use_options=False, include_tails=False, expansions=None):
    for patient, chart in sorted(benchmark.items()):
        windows = []
        for doc, text in sorted(chart["texts"].items()):
            words = list(re.finditer(r"\S+", text))
            offsets = list(range(0, len(words) - WIDTH + 1, WIDTH))
            if include_tails and offsets and offsets[-1] + WIDTH < len(words):
                offsets.append(len(words) - WIDTH)
            for offset in offsets:
                chunk = words[offset:offset + WIDTH]
                start, end = chunk[0].start(), chunk[-1].end()
                passage = " ".join(word.group() for word in chunk)
                windows.append((doc, offset, passage, vocabulary(passage), start, end))
        if len(windows) < 3:
            continue
        frequency = Counter(word for _, _, _, tokens, _, _ in windows for word in tokens)
        idf = {word: math.log((len(windows) + 1) / (count + 0.5))
               for word, count in frequency.items()}
        for question in chart["questions"]:
            options = [question[f"answer_{letter.lower()}"] for letter in CANDIDATES]
            if options.count(question["correct"]) != 1:
                continue
            query = vocabulary(question["question"])
            if use_options:
                query.update(vocabulary(" ".join(options)))
            key = f"{patient}:{question['No']}"
            added = vocabulary(expansions[key]) - query if expansions is not None else set()
            ranked = [(sum(idf[word] for word in sorted(query & tokens))
                       + 0.5 * sum(idf[word] for word in sorted(added & tokens)), doc, offset, passage, start, end)
                      for doc, offset, passage, tokens, start, end in windows]
            ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
            selected = []
            for candidate in ranked:
                _, doc, offset, _, _, _ = candidate
                if all(doc != row[1] or abs(offset - row[2]) >= WIDTH for row in selected):
                    selected.append(candidate)
                if len(selected) == 3:
                    break
            a, b, c = selected

            def annotated_overlap(passages):
                for _, doc, _, _, start, end in passages:
                    location = question.get("answer_location", {}).get(doc, {})
                    length = len(chart["texts"][doc])
                    if any(min(end, hi * length) > max(start, lo * length)
                           for lo, hi in zip(location.get("start", []), location.get("end", []))):
                        return True
                return False
            base = "\n\n".join(f"[{doc}] {text}" for _, doc, _, text, _, _ in (a, b))
            yield {
                "id": f"{patient}:{question['No']}", "patient": patient,
                "question": question["question"], "options": options,
                "gold": CANDIDATES[options.index(question["correct"])],
                "base": base, "expanded": f"{base}\n\n[{c[1]}] {c[3]}",
                "base_words": 2 * WIDTH,
                "evidence_overlap": [annotated_overlap(selected[:2]), annotated_overlap(selected)],
                "features": {"retrieval_gap": b[0] - c[0], "different_source": int(c[1] not in (a[1], b[1]))},
            }


def infer(cases):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Router inference requires an Ada GPU")
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}), flush=True)
    for reader, actions in zip(READERS, ((("accept", "base"), ("retrieve", "expanded")), (("escalate", "base"),))):
        tokenizer = AutoTokenizer.from_pretrained(reader, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(reader, torch_dtype=torch.float16).to("cuda").eval()
        labels = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in CANDIDATES]
        if any(len(tokens) != 1 for tokens in labels):
            raise ValueError(f"Expected single-token choices for {reader}")
        label_ids = [tokens[0] for tokens in labels]
        print(json.dumps({"reader": reader, "revision": model.config._commit_hash}), flush=True)
        for action, condition in actions:
            for start in range(0, len(cases), 4):
                batch = cases[start:start + 4]
                prompts = []
                for case in batch:
                    options = "\n".join(f"{letter}. {text}" for letter, text in zip(CANDIDATES, case["options"]))
                    message = {"role": "user", "content":
                               f"Use the chart excerpts to choose exactly one answer.\n\n{case[condition]}"
                               f"\n\n{case['question']}\n{options}"}
                    prompts.append(tokenizer.apply_chat_template([message], tokenize=False,
                                                                 add_generation_prompt=True) + "Answer:")
                inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, label_ids]
                    probabilities = logits.float().softmax(dim=-1).tolist()
                for case, probs in zip(batch, probabilities):
                    index = max(range(len(probs)), key=probs.__getitem__)
                    prediction = CANDIDATES[index]
                    case.setdefault("predictions", {})[action] = prediction
                    case.setdefault("correct", {})[action] = prediction == case["gold"]
                    if action == "accept":
                        first, second = sorted(probs, reverse=True)[:2]
                        case["features"].update(margin=first - second,
                                                entropy=-sum(p * math.log(p) for p in probs if p > 0))
                if start % 80 == 0:
                    print(f"{action} {start + len(batch)}/{len(cases)}", flush=True)
        del model
        torch.cuda.empty_cache()


def generate_search_terms(cases):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    reader = "Qwen/Qwen2.5-1.5B-Instruct"
    revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    tokenizer = AutoTokenizer.from_pretrained(reader, revision=revision, padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        reader, revision=revision, torch_dtype=torch.float16, local_files_only=True).eval().to("cuda")
    expansions = {}
    start = time.perf_counter()
    for offset in range(0, len(cases), 8):
        batch = cases[offset:offset + 8]
        prompts = []
        for row in batch:
            request = ("Write a comma-separated list of clinical terms and abbreviations to search "
                       "for in a patient's notes to answer the question. Include possible chart "
                       "wording and clinical synonyms. Use only search terms.\nQuestion: " + row["question"])
            prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": request}],
                                                        tokenize=False, add_generation_prompt=True))
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=32,
                                    pad_token_id=tokenizer.eos_token_id)
        suffix = output[:, inputs.input_ids.shape[1]:]
        expansions.update(zip((row["id"] for row in batch),
                              tokenizer.batch_decode(suffix, skip_special_tokens=True)))
        if offset % 80 == 0:
            print(json.dumps({"expanded": offset + len(batch)}), flush=True)
    print(json.dumps({"query_generator": reader, "revision": revision,
                      "generation_wall_seconds": time.perf_counter() - start}), flush=True)
    del model
    torch.cuda.empty_cache()
    return expansions


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LongHealth benchmark checksum mismatch")
    benchmark = json.loads(data)
    original = list(make_cases(benchmark, include_tails=True))
    generated = generate_search_terms(original)
    keys = list(generated)
    shuffled = keys[:]
    random.Random(71).shuffle(shuffled)
    shuffled = dict(zip(shuffled, (generated[key] for key in shuffled[1:] + shuffled[:1])))
    arms = {
        "question_only": original,
        "generated_terms": list(make_cases(benchmark, include_tails=True, expansions=generated)),
        "shuffled_terms": list(make_cases(benchmark, include_tails=True, expansions=shuffled)),
        "answer_options": list(make_cases(benchmark, include_tails=True, use_options=True)),
    }
    for arm, cases in arms.items():
        infer(cases)
        if [row["id"] for row in cases] != keys:
            raise ValueError("Cohort changed between retrieval arms")
        fields = ("id", "patient", "base_words", "features", "gold", "predictions", "correct", "evidence_overlap")
        with Path(f"choice-blind-{arm}.jsonl").open("w", encoding="utf-8") as out:
            for row in cases:
                payload = {key: row[key] for key in fields}
                if arm == "generated_terms":
                    payload["search_terms"] = generated[row["id"]]
                out.write(json.dumps(payload) + "\n")
        for metric, values in {
            "annotated_span_overlap_top2": [row["evidence_overlap"][0] for row in cases],
            **{action: [row["correct"][action] for row in cases]
               for action in ("accept", "retrieve", "escalate")},
        }.items():
            def measure(row):
                return row["evidence_overlap"][0] if metric == "annotated_span_overlap_top2" else row["correct"][metric]

            paired = {}
            for row, old, value in zip(cases, original, values):
                paired.setdefault(row["patient"], []).append(int(value) - int(measure(old)))
            print(json.dumps({"retrieval": arm, "metric": metric, "items": len(cases),
                              "rate": sum(values) / len(cases),
                              "versus_question_only": paired_gain(list(paired.values()))}), flush=True)
        for report in evaluate(cases):
            print(json.dumps({"retrieval": arm, **report}), flush=True)


if __name__ == "__main__":
    main()

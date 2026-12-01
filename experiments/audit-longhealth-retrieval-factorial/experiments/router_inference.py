"""Produce paired routing outcomes from LongHealth without using gold evidence."""
import hashlib
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

from crossed_pilot import CANDIDATES, READERS, WIDTH, paired_gain, vocabulary
from evaluate_router import evaluate
from longhealth_headroom import DIGEST, URL


def make_cases(benchmark, use_options=False, include_tails=False):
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
            ranked = [(sum(idf[word] for word in sorted(query & tokens)), doc, offset, passage, start, end)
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


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LongHealth benchmark checksum mismatch")
    benchmark = json.loads(data)
    arms = {
        "original": (False, False),
        "options": (True, False),
        "tails": (False, True),
        "options_and_tails": (True, True),
    }
    original = None
    for arm, flags in arms.items():
        cases = list(make_cases(benchmark, *flags))
        infer(cases)
        if original is None:
            original = cases
        assert [row["id"] for row in cases] == [row["id"] for row in original]
        fields = ("id", "patient", "base_words", "features", "gold", "predictions", "correct", "evidence_overlap")
        with Path(f"routing-{arm}.jsonl").open("w", encoding="utf-8") as out:
            for row in cases:
                out.write(json.dumps({key: row[key] for key in fields}) + "\n")
        print(json.dumps({"retrieval": arm, "items": len(cases),
                          "annotated_span_overlap_top2_top3": [sum(row["evidence_overlap"][i] for row in cases) / len(cases)
                                                               for i in range(2)]}), flush=True)
        for action in ("accept", "retrieve", "escalate"):
            paired = {}
            for row, old in zip(cases, original):
                paired.setdefault(row["patient"], []).append(int(row["correct"][action]) - int(old["correct"][action]))
            print(json.dumps({"retrieval": arm, "fixed_action": action,
                              "accuracy": sum(row["correct"][action] for row in cases) / len(cases),
                              "versus_original": paired_gain(list(paired.values()))}), flush=True)
        for report in evaluate(cases):
            print(json.dumps({"retrieval": arm, **report}), flush=True)


if __name__ == "__main__":
    main()

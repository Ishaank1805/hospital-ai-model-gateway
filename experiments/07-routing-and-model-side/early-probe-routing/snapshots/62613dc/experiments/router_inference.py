"""Produce paired routing outcomes from LongHealth without using gold evidence."""
import hashlib
import json
import math
import urllib.request
from collections import Counter
from pathlib import Path

from crossed_pilot import CANDIDATES, READERS, WIDTH, vocabulary
from evaluate_router import evaluate
from longhealth_headroom import DIGEST, URL


def make_cases(benchmark):
    for patient, chart in sorted(benchmark.items()):
        windows = []
        for doc, text in sorted(chart["texts"].items()):
            words = text.split()
            for offset in range(0, len(words) - WIDTH + 1, WIDTH):
                passage = " ".join(words[offset:offset + WIDTH])
                windows.append((doc, offset, passage, vocabulary(passage)))
        if len(windows) < 3:
            continue
        frequency = Counter(word for _, _, _, tokens in windows for word in tokens)
        idf = {word: math.log((len(windows) + 1) / (count + 0.5))
               for word, count in frequency.items()}
        for question in chart["questions"]:
            options = [question[f"answer_{letter.lower()}"] for letter in CANDIDATES]
            if options.count(question["correct"]) != 1:
                continue
            query = vocabulary(question["question"])
            ranked = [(sum(idf[word] for word in sorted(query & tokens)), doc, offset, passage)
                      for doc, offset, passage, tokens in windows]
            ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
            a, b, c = ranked[:3]
            base = "\n\n".join(f"[{doc}] {text}" for _, doc, _, text in (a, b))
            yield {
                "id": f"{patient}:{question['No']}", "patient": patient,
                "question": question["question"], "options": options,
                "gold": CANDIDATES[options.index(question["correct"])],
                "base": base, "expanded": f"{base}\n\n[{c[1]}] {c[3]}",
                "base_words": 2 * WIDTH,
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
                    outputs = model(**inputs, use_cache=False, logits_to_keep=1,
                                    output_hidden_states=action == "accept")
                    logits = outputs.logits[:, -1, label_ids]
                    if action == "accept":
                        layer = model.config.num_hidden_layers // 3
                        early = outputs.hidden_states[layer][:, -1].float().cpu().tolist()
                        for case, activation in zip(batch, early):
                            case["features"]["early"] = activation
                    del outputs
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
    cases = list(make_cases(json.loads(data)))
    print(json.dumps({"study": "LongHealth patient-held-out routing development",
                      "items": len(cases), "cohort": DIGEST, "quota_each": 0.25,
                      "window_words": WIDTH}), flush=True)
    infer(cases)
    fields = ("id", "patient", "base_words", "features", "gold", "predictions", "correct")
    with Path("routing-outcomes.jsonl").open("w", encoding="utf-8") as out:
        for case in cases:
            out.write(json.dumps({key: case[key] for key in fields}) + "\n")
    for report in evaluate(cases):
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

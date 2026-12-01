"""Produce paired routing outcomes from LongHealth without using gold evidence."""
import hashlib
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

from crossed_pilot import CANDIDATES, WIDTH, paired_gain, vocabulary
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


def main():
    import random

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path.home() / "tah"
    source = "b21548c8-9788-44a1-b9a8-acba08fc9a87"
    cache, = (root / "engine/runs" / source).rglob("routing-options_and_tails.jsonl")
    old = {row["id"]: row for row in map(json.loads, cache.read_text().splitlines())}
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LongHealth checksum mismatch")
    cases = list(make_cases(json.loads(data), use_options=True, include_tails=True))
    if set(old) != {row["id"] for row in cases}:
        raise ValueError("Cached predictions do not match the benchmark cohort")

    name = "microsoft/MediPhi-Instruct"
    revision = "8a52461577949784b8c447d557fa6b98a7d272df"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager").eval().to("cuda")
    tokens = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in CANDIDATES]
    if any(len(token) != 1 for token in tokens):
        tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in CANDIDATES]
    if any(len(token) != 1 for token in tokens) or len({token[0] for token in tokens}) != 5:
        raise ValueError(f"Invalid answer token IDs: {tokens}")
    label_ids = [token[0] for token in tokens]

    @torch.inference_mode()
    def score(row, choices):
        lines = "\n".join(f"{label}. {row['options'][CANDIDATES.index(choice)]}"
                          for label, choice in zip(CANDIDATES, choices))
        user = (f"Use the chart excerpts to choose exactly one answer.\n\n{row['base']}"
                f"\n\n{row['question']}\n{lines}")
        chat = tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat + "Answer:", return_tensors="pt").to("cuda")
        hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
        logits = model.lm_head(hidden)[label_ids[:len(choices)]].float()
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite scores for {row['id']}")
        return logits.log_softmax(dim=0).tolist()

    print(json.dumps({"cached_reader_run": source, "verifier": name, "revision": revision,
                      "gpu": torch.cuda.get_device_name(), "items": len(cases), "label_ids": label_ids}), flush=True)
    reports = []
    rng = random.Random(71)
    with Path("adjudication.jsonl").open("w", encoding="utf-8") as out:
        for index, row in enumerate(cases, 1):
            cached = old[row["id"]]
            if cached["gold"] != row["gold"]:
                raise ValueError(f"Cached gold mismatch for {row['id']}")
            first = cached["predictions"]["accept"]
            second = cached["predictions"]["escalate"]
            all_scores = score(row, CANDIDATES)
            unrestricted = CANDIDATES[max(range(5), key=all_scores.__getitem__)]
            policies = {"fixed_1_5b": first, "fixed_3b": second, "always_mediphi": unrestricted,
                        "disagreement_full": first, "disagreement_masked": first,
                        "disagreement_pair_one_pass": first, "disagreement_pair_both_orders": first,
                        "random_reader": first}
            if first != second:
                pair = (first, second) if rng.random() < .5 else (second, first)
                forward = score(row, pair)
                reverse = score(row, pair[::-1])[::-1]
                policies.update(
                    disagreement_full=unrestricted,
                    disagreement_masked=max(pair, key=lambda letter: all_scores[CANDIDATES.index(letter)]),
                    disagreement_pair_one_pass=pair[max(range(2), key=forward.__getitem__)],
                    disagreement_pair_both_orders=pair[max(range(2), key=lambda i: forward[i] + reverse[i])],
                    random_reader=pair[int(rng.random() < .5)],
                )
            report = {"id": row["id"], "patient": row["patient"], "gold": row["gold"],
                      "disagreement": first != second, "predictions": policies}
            reports.append(report)
            out.write(json.dumps(report) + "\n")
            if index % 50 == 0:
                print(json.dumps({"evaluated": index}), flush=True)

    disagreement_count = sum(row["disagreement"] for row in reports)
    print(json.dumps({"disagreements": disagreement_count,
                      "neither_reader_correct_on_disagreement": sum(
                          row["disagreement"] and row["gold"] not in
                          (row["predictions"]["fixed_1_5b"], row["predictions"]["fixed_3b"]) for row in reports)}), flush=True)
    for policy in reports[0]["predictions"]:
        def correct(row, arm):
            return int(row["predictions"][arm] == row["gold"])

        contrasts = {}
        for reference in ("fixed_3b", "disagreement_full", "disagreement_masked"):
            paired = {}
            for row in reports:
                paired.setdefault(row["patient"], []).append(correct(row, policy) - correct(row, reference))
            contrasts[reference] = paired_gain(list(paired.values()))
        print(json.dumps({"policy": policy,
                          "accuracy": sum(correct(row, policy) for row in reports) / len(reports),
                          "contrasts": contrasts}), flush=True)


if __name__ == "__main__":
    main()

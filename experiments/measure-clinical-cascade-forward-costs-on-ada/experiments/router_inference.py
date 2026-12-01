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
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LongHealth checksum mismatch")
    cases = list(make_cases(json.loads(data), use_options=True, include_tails=True))
    datasets = {}
    workers = (
        ("small", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "sdpa"),
        ("second", "Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", "sdpa"),
        ("specialist", "microsoft/MediPhi-Instruct", "8a52461577949784b8c447d557fa6b98a7d272df", "eager"),
    )
    for role, name, revision, attention in workers:
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation=attention).eval().to("cuda")
        tokens = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in CANDIDATES]
        if any(len(token) != 1 for token in tokens):
            tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in CANDIDATES]
        if any(len(token) != 1 for token in tokens):
            raise ValueError(f"Invalid answer encoding for {name}: {tokens}")
        labels = [token[0] for token in tokens]

        @torch.inference_mode()
        def score(row):
            t0 = time.perf_counter()
            lines = "\n".join(f"{label}. {option}" for label, option in zip(CANDIDATES, row["options"]))
            user = (f"Use the chart excerpts to choose exactly one answer.\n\n{row['base']}"
                    f"\n\n{row['question']}\n{lines}")
            chat = tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                                 tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(chat + "Answer:", add_special_tokens=role == "specialist",
                               return_tensors="pt").to("cuda")
            hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
            logits = model.lm_head(hidden)[labels].float().cpu()
            elapsed = time.perf_counter() - t0
            if not torch.isfinite(logits).all():
                raise ValueError(f"Nonfinite scores for {row['id']}")
            top = logits.softmax(dim=0).topk(2)
            return int(top.indices[0]), float(top.values[0] - top.values[1]), elapsed

        for row in cases[:12]:
            score(row)
        measurements = [score(row) for row in cases]
        datasets[role] = np.asarray(measurements)
        print(json.dumps({"role": role, "model": name, "revision": revision,
                          "accuracy": float(np.mean([CANDIDATES[i] == row["gold"]
                                                       for (i, _, _), row in zip(measurements, cases)])),
                          "mean_warm_seconds": float(datasets[role][:, 2].mean()),
                          "gpu": torch.cuda.get_device_name()}), flush=True)
        del model
        torch.cuda.empty_cache()

    np.savez_compressed("cascade-forward-costs.npz", ids=np.array([row["id"] for row in cases]), **datasets)
    small, second, specialist = (datasets[key] for key in ("small", "second", "specialist"))
    gold = np.array([CANDIDATES.index(row["gold"]) for row in cases])
    base = (small[:, 0] == gold).astype(int)
    updated = (specialist[:, 0] == gold).astype(int)
    order = np.argsort(small[:, 1], kind="stable")
    disagree = small[:, 0] != second[:, 0]
    for coverage in (.25, .5, .75, 1.):
        calls = order[:int(len(order) * coverage)]
        reroute = calls[disagree[calls]]
        routed = base.copy()
        routed[reroute] = updated[reroute]
        cost = second[calls, 2].sum() + specialist[reroute, 2].sum()
        comparable = order[np.cumsum(specialist[order, 2]) <= cost]
        confidence = base.copy()
        confidence[comparable] = updated[comparable]
        paired = {}
        for row, value in zip(cases, routed - confidence):
            paired.setdefault(row["patient"], []).append(int(value))
        print(json.dumps({"coverage": coverage, "second_reads": len(calls), "specialist_calls": len(reroute),
                          "extra_warm_seconds": float(cost), "confidence_calls": len(comparable),
                          "confidence_extra_warm_seconds": float(specialist[comparable, 2].sum()),
                          "accuracy": float(routed.mean()), "confidence_accuracy": float(confidence.mean()),
                          "versus_confidence": paired_gain(list(paired.values()))}), flush=True)


if __name__ == "__main__":
    main()

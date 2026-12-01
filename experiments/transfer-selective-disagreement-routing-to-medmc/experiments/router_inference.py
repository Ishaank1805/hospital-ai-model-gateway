"""Transfer a frozen disagreement gate from LongHealth to MedMCQA."""
import hashlib
import json
import random
from pathlib import Path

CANDIDATES = "ABCD"


def main():
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = Path.home() / "tah" / "datasets" / "medmcqa"
    rows = []
    for offset in (700, 1800, 2900, 4000):
        path = directory / f"validation-{offset}.json"
        raw = path.read_bytes()
        print(json.dumps({"offset": offset, "sha256": hashlib.sha256(raw).hexdigest()}), flush=True)
        rows.extend(entry["row"] for entry in json.loads(raw)["rows"])
    rows = [row for row in rows if row["choice_type"] == "single" and row["cop"] in range(4)
            and all(row.get("op" + c) for c in "abcd")]
    random.Random(312).shuffle(rows)
    cases = [{"id": row["id"], "question": row["question"],
              "options": [row["op" + c] for c in "abcd"],
              "gold": CANDIDATES[row["cop"]]} for row in rows[:240]]
    if len({row["id"] for row in cases}) != 240:
        raise ValueError("Expected 240 unique transfer questions")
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
            user = f"{row['question']}\n{lines}\nChoose the correct option A-D."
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
    for coverage in (.5,):
        calls = order[:int(len(order) * coverage)]
        reroute = calls[disagree[calls]]
        routed = base.copy()
        routed[reroute] = updated[reroute]
        cost = second[calls, 2].sum() + specialist[reroute, 2].sum()
        comparable = order[np.cumsum(specialist[order, 2]) <= cost]
        confidence = base.copy()
        confidence[comparable] = updated[comparable]
        delta = routed - confidence
        rng = np.random.default_rng(762)
        interval = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"coverage": coverage, "second_reads": len(calls), "specialist_calls": len(reroute),
                          "extra_warm_seconds": float(cost), "confidence_calls": len(comparable),
                          "confidence_extra_warm_seconds": float(specialist[comparable, 2].sum()),
                          "accuracy": float(routed.mean()), "confidence_accuracy": float(confidence.mean()),
                          "gain_vs_confidence": float(delta.mean()), "paired_95ci": interval.tolist()}), flush=True)


if __name__ == "__main__":
    main()

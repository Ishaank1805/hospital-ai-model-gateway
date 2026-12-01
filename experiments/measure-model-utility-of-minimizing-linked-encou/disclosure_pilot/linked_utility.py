"""Score paired chief complaint extraction on linked synthetic encounters."""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from date_replay import DATE, PROVIDER, cases, requests

COMPLAINT = re.compile(r"(?im)^CHIEF COMPLAINT:[ \t]*\n?([^\n]+)")
LABELS = "ABCD"
REVISIONS = {"edge": ("2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
             "cloud": ("9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")}


def items():
    sessions = []
    for case in cases:
        turns = requests(case)
        if len(turns) < 5:
            continue
        parsed = [(note, question, COMPLAINT.search(note)) for _, note, question in turns[:5]]
        if all(match and match[1].strip() for _, _, match in parsed):
            sessions.append(parsed)
    vocabulary = sorted({match[1].strip() for parsed in sessions for _, _, match in parsed})
    rng = random.Random(61982)
    for patient, parsed in enumerate(sessions):
        for index, (note, question, match) in enumerate(parsed):
            gold = match[1].strip()
            familiar = {other[1].strip() for _, _, other in parsed}
            distractors = rng.sample(sorted(familiar - {gold}), min(3, len(familiar) - 1))
            distractors += rng.sample([v for v in vocabulary if v not in familiar],
                                      3 - len(distractors))
            options = distractors + [gold]
            rng.shuffle(options)
            visible_options = "\n".join(f"{key}. {value}" for key, value in zip(LABELS, options))
            note = PROVIDER.sub("Provider: [provider]", note)
            masked_question = DATE.sub("[date]", question)
            variants = {"full_masked": DATE.sub("[date]", note), "one_anchor": DATE.sub("", note),
                        "task_field": f"Chief complaint: {gold}", "question_only": ""}
            for arm, evidence in variants.items():
                prompt = DATE.sub("[date]", f"{masked_question}\n{visible_options}\n"
                                 f"Evidence:\n{evidence}\nAnswer with the letter only.")
                assert not DATE.search(prompt)
                yield patient, index, arm, prompt, options.index(gold)


def main(role):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    size, revision = REVISIONS[role]
    path = Path(f"/scratch/anivarth/models/Qwen3.5-{size}-{revision}")
    assert (path / ".download-complete").read_text().strip() == revision
    assert torch.cuda.device_count() == 4
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, dtype=torch.float16, device_map="balanced",
        max_memory={i: "9GiB" for i in range(4)}, attn_implementation="sdpa",
    ).eval()
    print(json.dumps({"role": role, "revision": revision, "torch": torch.__version__,
                      "transformers": transformers.__version__}), flush=True)
    encoded = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    assert all(len(ids) == 1 for ids in encoded)
    ids = [token[0] for token in encoded]
    counts, correct, byte_counts = Counter(), Counter(), Counter()
    with Path(f"{role}-linked.jsonl").open("w") as stream, torch.inference_mode():
        for patient, turn, arm, prompt, gold in items():
            formatted = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
            assert inputs.input_ids.shape[-1] <= 2500
            output = model(**inputs.to(model.get_input_embeddings().weight.device),
                           logits_to_keep=1, use_cache=False)
            logits = output.logits[0, -1, ids].float().cpu()
            assert torch.isfinite(logits).all()
            hit = logits.argmax().item() == gold
            stream.write(json.dumps({"patient": patient, "turn": turn, "arm": arm,
                                     "correct": hit, "bytes": len(prompt.encode())}) + "\n")
            counts[arm] += 1
            correct[arm] += hit
            byte_counts[arm] += len(prompt.encode())
    for arm, count in counts.items():
        print(json.dumps({"role": role, "arm": arm, "items": count, "patients": count // 5,
                          "accuracy": correct[arm] / count, "mean_request_bytes": byte_counts[arm] / count}))


if __name__ == "__main__":
    main(sys.argv[1])

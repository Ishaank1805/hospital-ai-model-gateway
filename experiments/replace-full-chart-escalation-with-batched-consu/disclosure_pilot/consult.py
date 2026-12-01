"""Chart-free consultation pilot on the existing synthetic QA cohort."""
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

LABELS = "ABCDE"
MODELS = {"edge": ("2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
          "cloud": ("9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")}
TASKS = {
    "cc-date": "Find the chief complaint at a specified encounter date.",
    "cc-dx": "Find the chief complaint at the encounter that first documents a specified diagnosis.",
}
QUESTIONS = (
    ("Which note section usually contains the requested field?",
     "How should the reader distinguish that field from details elsewhere in the note?"),
    ("What rule identifies the relevant encounter in a multi-encounter record?",
     "What ambiguity would make that rule unsafe to apply?"),
    ("How can a reader distinguish a historical mention from an asserted diagnosis?",
     "What should a reader check when the first mention and first diagnosis differ?"),
    ("How should a reader compare two plausible answers against the source evidence?",
     "What missing evidence should lead the reader to abstain?"),
)
GENERIC = ("What general procedure would help a reader solve this task?",
           "What common mistake should the reader check for?")


def cloud_prompt(kind, batch=None):
    task = TASKS[kind]
    if batch is None:
        return (f"Task type: {task}\nThe chart, patient question and choices are unavailable. "
                "Give a short initial assessment of whether a patient answer is determinable "
                "and one practical rule for the local reader. Do not invent facts.")
    questions = GENERIC if batch == "generic" else QUESTIONS[batch]
    return (f"Task type: {task}\nYou have no patient chart. Answer both questions as general "
            "guidance independently and concisely. State any assumption. No patient diagnosis.\n"
            + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1)))


class Reader:
    def __init__(self, role):
        size, revision = MODELS[role]
        path = Path(f"/scratch/anivarth/models/Qwen3.5-{size}-{revision}")
        assert (path / ".download-complete").read_text().strip() == revision
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, local_files_only=True, dtype=torch.float16, device_map="balanced",
            max_memory={i: "9GiB" for i in range(4)}, attn_implementation="sdpa").eval()
        devices = {p.device.index for p in self.model.parameters()}
        assert devices == set(range(4)), devices
        self.device = self.model.get_input_embeddings().weight.device
        self.labels = [self.tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
        assert all(len(x) == 1 for x in self.labels)
        self.labels = [x[0] for x in self.labels]

    def inputs(self, message):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        result = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        assert result.input_ids.shape[-1] <= 3000
        return result.to(self.device)

    def answer(self, text, options=5):
        output = self.model(**self.inputs(text), logits_to_keep=1, use_cache=False)
        scores = output.logits[0, -1, self.labels[:options]].float()
        assert torch.isfinite(scores).all()
        return LABELS[scores.argmax().item()]

    def advice(self, text):
        inputs = self.inputs(text)
        sequence = self.model.generate(**inputs, do_sample=False, max_new_tokens=96,
                                       temperature=None, top_p=None, top_k=None)
        tokens = sequence[0, inputs.input_ids.shape[-1]:]
        advice = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        assert advice
        return {"text": advice, "input_tokens": inputs.input_ids.shape[-1],
                "output_tokens": len(tokens), "bytes": len(text.encode())}


def local_context(case, cap=6500):
    question = case["question"]
    terms = set(re.findall(r"\w+", question.lower()))
    notes = case["documents"].split("\n\n-------------- NEW DOCUMENT --------------\n\n")
    ranked = sorted(notes, key=lambda n: len(terms & set(re.findall(r"\w+", n.lower()))), reverse=True)
    chart = "\n\n".join(ranked)[:cap]
    return f"Question: {question}\n{case['options']}\nLocal chart excerpt:\n{chart}"


def cloud():
    reader = Reader("cloud")
    cache = {}
    for kind in TASKS:
        for batch in (None, "generic", *range(len(QUESTIONS))):
            # No patient text or identifiers enter this code path.
            cache[f"{kind}:{batch}"] = reader.advice(cloud_prompt(kind, batch))
    suffix = "\nUse the supplied evidence. Answer with one option letter."
    for case in load_cases():
        compact = local_context(case, 2400)
        wide = local_context(case)
        cache[case["id"]] = {"initial_answer": reader.answer(compact + suffix),
                              "wide_answer": reader.answer(wide + suffix),
                              "initial_bytes": len(compact.encode()),
                              "wide_bytes": len(wide.encode())}
    Path("public-advice.json").write_text(json.dumps(cache))
    print(json.dumps({"public_prompt_count": 2 * (2 + len(QUESTIONS)), "generation_cap": 96,
                      "cloud_revision": MODELS["cloud"][1], "followup_chart_bytes": 0}))


def load_cases():
    with gzip.open("cohort.jsonl.gz", "rt") as stream:
        cases = [json.loads(line) for line in stream]
    assert len(cases) == len({c["patient_id"] for c in cases}) == 160
    return cases


def edge():
    reader = Reader("edge")
    cache = json.loads(Path("public-advice.json").read_text())
    bank = "\n".join(f"{c}. {' / '.join(q)}" for c, q in zip(LABELS, QUESTIONS))
    cohort = Path("cohort.jsonl.gz")
    cases = load_cases()
    rows = []
    costs = Counter()
    print(json.dumps({"cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
                      "edge_revision": MODELS["edge"][1], "torch": torch.__version__}))
    for case in cases:
        kind = case["kind"]
        context = local_context(case)
        initial = cache[case["id"]]
        cloud_choice = initial["initial_answer"]
        suffix = "\nUse local evidence. Answer with one option letter."
        gold, = [option[0] for option in case["options"].splitlines() if option[3:] == case["correct"]]
        base = reader.answer(context + suffix)
        first = f"\nInitial local answer: {base}. Initial compact-context cloud answer: {cloud_choice}."
        choose = f"\nPick the question pair most useful to check your tentative answer.\n{bank}\nAnswer with its letter."
        disagree = base != cloud_choice
        row = {"kind": kind, "gold": gold, "local": base, "cloud_initial": cloud_choice,
               "disagreement": disagree, "initial_bytes": initial["initial_bytes"],
               "longer_context_fallback": initial["wide_answer"] if disagree else base}
        if disagree:
            pick = LABELS.index(reader.answer(context + first + choose, 4))
            pre = LABELS.index(reader.answer(context + f"\nTentative local answer: {base}" + choose, 4))
            row.update(selected=pick, selected_without_advice=pre,
                       initial_advice=reader.answer(context + first + suffix))
            for arm, batch in (("generic", "generic"), ("targeted", pick), ("pre_advice", pre)):
                response = cache[f"{kind}:{batch}"]
                for metric in ("input_tokens", "output_tokens", "bytes"):
                    costs[f"{arm}_{metric}"] += response[metric]
                row[arm] = reader.answer(context + first +
                                        f"\nFollow-up cloud advice: {response['text']}" + suffix)
            costs["longer_context_fallback_bytes"] += initial["wide_bytes"]
        else:
            row.update(dict.fromkeys(("initial_advice", "generic", "targeted", "pre_advice"), base))
        rows.append(row)
        if len(rows) % 20 == 0:
            print(json.dumps({"scored": len(rows)}), flush=True)
    Path("consultation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    rng = np.random.default_rng(730)
    for kind in ("all", "disagreement", *TASKS):
        subset = [r for r in rows if kind in ("all", r["kind"]) or
                  (kind == "disagreement" and r["disagreement"])]
        if not subset:
            continue
        index = rng.integers(len(subset), size=(5000, len(subset)))
        for arm in ("local", "cloud_initial", "initial_advice", "generic", "targeted", "pre_advice", "longer_context_fallback"):
            correct = np.array([r[arm] == r["gold"] for r in subset], dtype=int)
            output = {"kind": kind, "arm": arm, "n": len(subset), "accuracy": correct.mean()}
            for ref in ("local", "generic"):
                delta = correct - np.array([r[ref] == r["gold"] for r in subset], dtype=int)
                output[f"vs_{ref}"] = {"gain": delta.mean(), "rescues": int(sum(delta > 0)),
                                      "regressions": int(sum(delta < 0)),
                                      "paired_95ci": np.quantile(delta[index].mean(axis=1), [.025,.975]).tolist()}
            print(json.dumps(output))
    print(json.dumps({"logical_followup_traffic_totals": costs,
                      "initial_bytes_total": sum(r["initial_bytes"] for r in rows),
                      "disagreements": sum(r["disagreement"] for r in rows),
                      "changed_question_pair": sum(r["selected"] != r["selected_without_advice"] for r in rows if r["disagreement"]),
                      "targeted_pairs": Counter(r["selected"] for r in rows if r["disagreement"])}))


if __name__ == "__main__":
    assert torch.cuda.device_count() == 4
    with torch.inference_mode():
        {"cloud": cloud, "edge": edge}[sys.argv[1]]()

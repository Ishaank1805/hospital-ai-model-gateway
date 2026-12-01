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


PREVIOUS = (Path.home() / "tah/engine/runs/bfcb757f-29d6-4aa7-acbf-df759d078217"
            / "repo/disclosure_pilot")
GROUNDED_ARMS = ("grounded_generic", "grounded_targeted")


def prior_rows(cases):
    rows = [json.loads(line) for line in (PREVIOUS / "consultation.jsonl").read_text().splitlines()]
    assert len(rows) == len(cases)
    assert (PREVIOUS / "cohort.jsonl.gz").read_bytes() == Path("cohort.jsonl.gz").read_bytes()
    for case, row in zip(cases, rows):
        gold, = [option[0] for option in case["options"].splitlines() if option[3:] == case["correct"]]
        assert (row["kind"], row["gold"]) == (case["kind"], gold)
        assert row["disagreement"] == (row["local"] != row["cloud_initial"])
        assert row["initial_bytes"] == len(local_context(case, 2400).encode())
    return rows


def cloud():
    reader = Reader("cloud")
    cases = load_cases()
    previous = json.loads((PREVIOUS / "public-advice.json").read_text())
    rows = prior_rows(cases)
    with Path("grounded-advice.jsonl").open("w") as output:
        for case, row in zip(cases, rows):
            if not row["disagreement"]:
                continue
            compact = local_context(case, 2400)
            assert previous[case["id"]]["initial_answer"] == row["cloud_initial"]
            result = {"id": case["id"], "existing_request_bytes": len(compact.encode())}
            for arm, questions in zip(GROUNDED_ARMS, (GENERIC, QUESTIONS[row["selected"]])):
                prompt = ("Use the same supplied excerpt and choices to answer both questions. "
                          "Flag any conclusion the excerpt cannot support. Keep the reply concise.\n"
                          + compact + "\n"
                          + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1)))
                result[arm] = reader.advice(prompt)
            output.write(json.dumps(result) + "\n")
            output.flush()
    print(json.dumps({"cloud_revision": MODELS["cloud"][1], "followup_new_chart_bytes": 0,
                      "generation_cap": 96, "disagreements": sum(r["disagreement"] for r in rows)}))


def load_cases():
    with gzip.open("cohort.jsonl.gz", "rt") as stream:
        cases = [json.loads(line) for line in stream]
    assert len(cases) == len({c["patient_id"] for c in cases}) == 160
    return cases


def edge():
    reader = Reader("edge")
    cohort = Path("cohort.jsonl.gz")
    cases = load_cases()
    rows = prior_rows(cases)
    responses = [json.loads(line) for line in Path("grounded-advice.jsonl").read_text().splitlines()]
    cache = {r["id"]: r for r in responses}
    assert len(cache) == len(responses) == sum(r["disagreement"] for r in rows)
    costs = Counter()
    print(json.dumps({"cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
                      "edge_revision": MODELS["edge"][1], "torch": torch.__version__}))
    for case, row in zip(cases, rows):
        if row["disagreement"]:
            context = local_context(case)
            first = (f"\nInitial local answer: {row['local']}. "
                     f"Initial compact-context cloud answer: {row['cloud_initial']}.")
            reply = cache[case["id"]]
            for arm in GROUNDED_ARMS:
                response = reply[arm]
                row[arm] = reader.answer(context + first +
                    f"\nFollow-up cloud advice: {response['text']}\nUse local evidence. Answer with one option letter.")
                for metric in ("input_tokens", "output_tokens", "bytes"):
                    costs[f"{arm}_{metric}"] += response[metric]
        else:
            row.update(dict.fromkeys(GROUNDED_ARMS, row["local"]))
    Path("consultation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    rng = np.random.default_rng(730)
    for kind in ("all", "disagreement", *TASKS):
        subset = [r for r in rows if kind in ("all", r["kind"]) or
                  (kind == "disagreement" and r["disagreement"])]
        if not subset:
            continue
        index = rng.integers(len(subset), size=(5000, len(subset)))
        for arm in ("local", "cloud_initial", "initial_advice", "generic", "targeted", "pre_advice", "longer_context_fallback", *GROUNDED_ARMS):
            correct = np.array([r[arm] == r["gold"] for r in subset], dtype=int)
            output = {"kind": kind, "arm": arm, "n": len(subset), "accuracy": correct.mean()}
            for ref in ("local", "initial_advice", "grounded_generic", "longer_context_fallback"):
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

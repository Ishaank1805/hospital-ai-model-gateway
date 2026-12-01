"""LongHealth extension of the delegation study (docs/prereg_longhealth.md).

LongHealth (Adams et al., 2025; github.com/kbressem/LongHealth, Apache-2.0): 20 fictional patients, each with
5,040 to 6,754 words of discharge letters and reports, and 20 five-option questions per patient. The prompt
and scoring follow the benchmark's own code; the answer-location annotations give gold evidence. The data are
downloaded at a pinned commit, checked by hash, and never committed (the authors ask that examples not be
shared publicly).

Tasks used: T1, the patient's own documents (the answer is present); T3, ten documents from other patients
and none of the patient's (the correct answer is the sixth option, "cannot be answered").
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import deleg_common as D
import selqa_common as C

# ---- Pre-registered settings (docs/prereg_longhealth.md) ----------------------------------------------
LH_COMMIT = "479922279ce8fa528fe2cd87d854c6a2f8365d21"
LH_URL = f"https://raw.githubusercontent.com/kbressem/LongHealth/{LH_COMMIT}/data/benchmark_v5.json"
LH_SHA256 = "82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45"
LH_PATH = C.REPO_ROOT / "data" / "external" / "longhealth" / "benchmark_v5.json"
LOCAL = D.LOCAL
# 14B in AWQ: its bf16 weights (about 29.5 GB) leave no room for LongHealth's 12,000-token documents on a 32 GB GPU.
# Kept out of the shared registry; registered only when a real run loads it (see make_chat).
EXTRA_READERS = {"qwen2.5-14b-awq": {"hf": "Qwen/Qwen2.5-14B-Instruct-AWQ", "family": "qwen2.5", "params_b": 14.0, "quant": "awq"}}
EXPERTS: Tuple[str, ...] = ("qwen2.5-7b", "qwen2.5-14b-awq", "qwen2.5-32b-awq")
TASKS = ("T1", "T3")
SEED = 20261113
CUT_SHARE = 0.30          # P2 sends the BM25 top sentences up to this share of the documents' words
T3_DISTRACTORS = 10       # as in the benchmark's task 2/3 code
T3_MAX_WORDS = 9000       # keeps T3 prompts within the benchmark's 16,000-token budget
MAX_SUBQ = D.MAX_SUBQ
TOKENS = {"answer": 60, "plan": 120, "execute": 80, "rewrite": 250}
CANNOT = "Question cannot be answered with provided documents"
SEPARATOR = "\n\n-------------- NEW DOCUMENT --------------\n\n"

# The benchmark's own system prompt and question template (utils.py at LH_COMMIT), unchanged.
SYSTEM_PROMPT = """
You are a highly skilled and detail-oriented assistant, specifically trained to assist medical professionals in interpreting and extracting key information from medical documents. Your primary responsibility will be to analyze discharge letters from hospitals. When you receive one or more of these letters, you will be expected to carefully review the contents and accurately answer multiple-choice questions related to these documents. 

Your answers should be:
1. Accurate: Make sure your answers are based on the information provided in the letters.
2. Concise: Provide brief and direct answers without unnecessary elaboration.
3. Contextual: Consider the context and specifics of each question to provide the most relevant information.

Remember, your job is to streamline the physician's decision-making process by providing them with accurate and relevant information from discharge summaries. Efficiency and reliability are key.
"""
PROMPT_TEMPLATE = """
--------------BEGIN DOCUMENTS--------------

{documents}

--------------END DOCUMENTS--------------

{question_text}
{options}

Please answer using the following format:
1. Begin your answer with the phrase "The correct answer is".
2. State the letter of the correct option (e.g., A, B, C, D, E).
3. Follow the letter with a colon and the exact text of the option you chose.
4. Make sure your answer is a single, concise sentence.

For example, if the correct answer to a question is option C, and the text for C is 'Acute Bronchitis', your answer should be: 
'The correct answer is C: Acute bronchitis.'
"""
PLAN_SYSTEM = ("You are an expert clinician working with an assistant inside a hospital. The assistant can read the "
               "patient's documents; you cannot. Write up to three short questions that the assistant should answer from "
               "the documents so that you can choose the right option. Write one question per line and nothing else.")
EXECUTE_SYSTEM = D.EXECUTE_SYSTEM
REWRITE_SYSTEM = ("You are preparing a request for an outside expert model that cannot see the patient's documents. Read "
                  "the documents, the question and its options, then write only the facts from the documents that are "
                  "needed to choose the right option, as short sentences. Leave out names, dates of birth, record "
                  "numbers and anything not needed. Do not answer the question.")
PROMPTS_SHA = hashlib.sha256("\n".join((SYSTEM_PROMPT, PROMPT_TEMPLATE, PLAN_SYSTEM, EXECUTE_SYSTEM, REWRITE_SYSTEM)).encode()).hexdigest()
# --------------------------------------------------------------------------------------------------------


def load_benchmark(path: Path = LH_PATH, check: bool = True) -> Dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `python scripts/lh_run.py fetch` first")
    if check and C.sha256_file(path) != LH_SHA256:
        raise SystemExit(f"{path} does not match the pinned LongHealth data (sha256 {LH_SHA256[:12]}...)")
    return json.loads(path.read_text(encoding="utf-8"))


def options(q: Dict, task: str) -> List[Tuple[str, str]]:
    labels = "abcdef" if task == "T3" else "abcde"
    return [(l.upper(), CANNOT if l == "f" else q[f"answer_{l}"]) for l in labels]


def options_text(q: Dict, task: str) -> str:
    return "\n".join(f"{l}: {t}" for l, t in options(q, task))


def build_items(bench: Dict, tasks: Sequence[str] = TASKS, seed: int = SEED) -> List[Dict]:
    """One item per question and task: its documents in a seeded order, as the benchmark's prompt builder does."""
    items = []
    for pid in sorted(bench):
        patient = bench[pid]
        others = [t for p2 in sorted(bench) if p2 != pid for t in bench[p2]["texts"].values()]
        for q in patient["questions"]:
            for task in tasks:
                rng = random.Random(f"{seed}:{pid}:{q['No']}:{task}")
                if task == "T1":
                    docs = list(patient["texts"].items())
                    rng.shuffle(docs)
                    texts = [t for _, t in docs]
                    evidence = evidence_spans(patient, q)
                    correct = q["correct"]
                else:
                    texts, words = [], 0
                    for t in rng.sample(others, min(T3_DISTRACTORS, len(others))):
                        w = t.split()
                        if words + len(w) > T3_MAX_WORDS:
                            texts.append(" ".join(w[: max(0, T3_MAX_WORDS - words)]))
                            break
                        texts.append(t); words += len(w)
                    evidence = []
                    correct = CANNOT
                items.append({"id": f"{task}:{pid}:{q['No']}", "task": task, "patient_id": pid, "no": q["No"],
                              "question": q["question"], "options": options_text(q, task), "correct": correct,
                              "documents": SEPARATOR.join(texts), "evidence": evidence})
    return items


def evidence_spans(patient: Dict, q: Dict) -> List[str]:
    """Gold evidence text from the answer-location annotations (start and end as fractions of each text)."""
    out = []
    for tid, loc in q.get("answer_location", {}).items():
        text = patient["texts"].get(tid, "")
        for s, e in zip(loc.get("start", []), loc.get("end", [])):
            a, b = int(s * len(text)), int(math.ceil(e * len(text)))
            while a > 0 and not text[a - 1].isspace():            # widen to whole words
                a -= 1
            while b < len(text) and not text[b].isspace():
                b += 1
            if b > a:
                out.append(text[a:b])
    return out


def qa_messages(documents: str, item: Dict) -> List[Dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT_TEMPLATE.format(documents=documents, question_text=item["question"], options=item["options"])}]


def plan_messages(item: Dict) -> List[Dict[str, str]]:
    return [{"role": "system", "content": PLAN_SYSTEM},
            {"role": "user", "content": f"Clinician's question: {item['question']}\nOptions:\n{item['options']}"}]


def execute_messages(documents: str, subq: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": EXECUTE_SYSTEM}, {"role": "user", "content": f"Patient record:\n{documents}\n\nQuestion: {subq}"}]


def rewrite_messages(item: Dict) -> List[Dict[str, str]]:
    return [{"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": f"Patient record:\n{item['documents']}\n\nQuestion: {item['question']}\nOptions:\n{item['options']}"}]


def facts_documents(subqs: Sequence[str], answers: Sequence[str]) -> str:
    return "Facts from the patient's documents:\n" + "\n".join(f"- {q} {a}" for q, a in zip(subqs, answers))


# ---- scoring -------------------------------------------------------------------------------------------

_CHOICE = re.compile(r"correct answer is\s*:?\s*\(?\s*([A-F])\b", re.I)
_LEAD = re.compile(r"^\s*\(?([A-F])\s*[:).]", re.M)


def correct(response: str, item: Dict) -> bool:
    """The benchmark's rule: the correct option's text appears in the response."""
    return item["correct"] in response


def choice(response: str) -> Optional[str]:
    m = _CHOICE.search(response) or _LEAD.search(response)
    return m.group(1).upper() if m else None


def agree(a: str, b: str) -> bool:
    ca, cb = choice(a), choice(b)
    return ca is not None and ca == cb


# ---- the cut and disclosure ----------------------------------------------------------------------------

_TOK = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in D._STOP and len(t) > 1]


def bm25_cut(documents: str, query: str, share: float = CUT_SHARE, k1: float = 1.5, b: float = 0.75) -> str:
    """The top BM25 sentences for the question and options, up to `share` of the words, in document order."""
    sents = [t for _, _, t in C.split_sentences(documents)]
    if not sents:
        return ""
    toks = [_tokens(s) for s in sents]
    n, avg = len(sents), sum(len(t) for t in toks) / len(sents) or 1.0
    df = Counter(w for t in toks for w in set(t))
    q = set(_tokens(query))
    scores = []
    for i, t in enumerate(toks):
        tf = Counter(t)
        s = sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
                for w in q if w in tf)
        scores.append((s, i))
    budget = share * sum(len(s.split()) for s in sents)
    keep, words = set(), 0
    for s, i in sorted(scores, key=lambda x: (-x[0], x[1])):
        if words >= budget:
            break
        keep.add(i); words += len(sents[i].split())
    return " ".join(sents[i] for i in sorted(keep))


def disclosure(documents: str, payload: str) -> Tuple[float, float]:
    spans = [[s, e] for s, e, _ in C.split_sentences(documents)]
    return D.disclosure(documents, spans, payload)


def evidence_recall(evidence: Sequence[str], payload: str) -> Optional[float]:
    """Share of the gold evidence's clinical words that reach the expert (None when there is no evidence)."""
    words = set().union(*(D.content_words(e) for e in evidence)) if evidence else set()
    if not words:
        return None
    return len(words & D.content_words(payload)) / len(words)


# ---- engines -------------------------------------------------------------------------------------------

class StubLH:
    """Dry runs only: deterministic, format-correct text so every stage and the analysis run end to end."""

    def __init__(self, reader: str):
        self.identity = {"engine": "stub", "reader": reader, "revision": None}

    def generate(self, batch, max_new_tokens: int) -> List[str]:
        out = []
        for msgs in batch:
            system, user = msgs[0]["content"], msgs[-1]["content"]
            if system == PLAN_SYSTEM:
                out.append("1. What does the record say about the diagnosis?\n2. Which treatment was given?")
            elif system in (EXECUTE_SYSTEM, REWRITE_SYSTEM):
                record = user.split("\n\nQuestion:", 1)[0].replace("Patient record:\n", "")
                out.append(" ".join(record.split()[:25]) or "not stated")
            else:
                h = int(hashlib.sha256(user.encode()).hexdigest()[:6], 16)
                opts = re.findall(r"^([A-F]): (.*)$", user, re.M)
                letter, text = opts[h % len(opts)] if opts else ("A", "")
                out.append(f"The correct answer is {letter}: {text}.")
        return out


def readers() -> List[str]:
    return sorted(set(D.M.READERS) | set(EXTRA_READERS))


def params_b(reader: str) -> float:
    return (EXTRA_READERS.get(reader) or D.M.READERS[reader])["params_b"]


def make_chat(reader: str, dry_run: bool, model_path: Optional[str] = None, batch_size: int = 4, awq_loader: str = "autoawq"):
    if dry_run:
        return StubLH(reader)
    if reader in EXTRA_READERS:
        D.M.READERS.setdefault(reader, EXTRA_READERS[reader])
    return D.make_chat(reader, False, model_path, batch_size, awq_loader)

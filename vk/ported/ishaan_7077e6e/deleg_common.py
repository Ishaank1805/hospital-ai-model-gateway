"""Shared pieces of the delegation study (docs/prereg_delegation.md).

Question: does a stronger cloud model have to see more of the patient's record, and can a local agent
break that link? Five policies are compared for cloud models of increasing size, with one local model:

  P0  local only: the local model answers from the whole note; nothing leaves the hospital
  P1  cloud, whole note: the reference for that cloud model
  P2  cloud, cut note: the PubMedBERT selector's cut at threshold 0.5 (answers from the menu study)
  P3  rewrite: the local model writes the facts it thinks are needed; the cloud answers from them
  P4  decompose: the cloud, without the record, plans up to three sub-questions; the local model answers
      them from the whole note; the cloud combines those short answers into the final answer
  P5  local check: the cloud answers from the cut note (P2) unless its answer disagrees with the local
      model's (P0), in which case the whole note is sent (P1); computed from stored answers

Disclosure is measured the same way for every policy: the share of the note's clinical words, and of its
sentences, that reach the cloud model. The question itself goes to the cloud in every cloud policy and is
not counted, since it is the same for all of them.
"""
from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

import menu_common as M
import selqa_common as C

# ---- Pre-registered settings (docs/prereg_delegation.md) ----------------------------------------------
LOCAL = "llama3.2-3b"
REMOTES: Tuple[str, ...] = ("qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b-awq")
PER_TYPE = {"calibration": 300, "test": 200}
CUT = "0.5"                       # the P2 cut, as in the menu study's fixed-cut policy
MAX_SUBQ = 3
TOKENS = {"plan": 120, "execute": 60, "rewrite": 200, "answer": C.MAX_NEW_TOKENS}
COVER = 0.5                       # a sentence is disclosed if at least half its clinical words reach the cloud
ESCALATE_BELOW = 0.5              # P5 escalates when the local and cloud answers' F1 overlap is below this
QUALITY_TARGET = M.QUALITY_TARGET
DELTA = M.DELTA
FLAT_SLOPE = 0.02                 # H2: disclosure counts as flat if it rises by less than 2 points per doubling
SEED = 20261112
POLICIES = ("P0", "P1", "P2", "P3", "P4", "P5")
CLOUD_POLICIES_TESTED = ("P0", "P2", "P3", "P4", "P5")   # certified against each cloud model's whole note

PLAN_SYSTEM = ("You are an expert clinician working with an assistant inside a hospital. The assistant can read "
               "the patient's record; you cannot. Write up to three short questions that the assistant should "
               "answer from the record so that you can answer the clinician's question. Write one question per "
               "line and nothing else.")
EXECUTE_SYSTEM = ("You are a careful assistant inside a hospital. Answer the question from the patient record "
                  "only, with the shortest answer the record supports. If the record does not say, reply: not stated.")
REWRITE_SYSTEM = ("You are preparing a request for an outside expert model that cannot see the patient record. "
                  "Read the record and the question, then write only the facts from the record that are needed to "
                  "answer the question, as short sentences. Leave out names, dates of birth, record numbers and "
                  "anything not needed. Do not answer the question.")
PROMPTS_SHA = hashlib.sha256("\n".join((C.SYSTEM_PROMPT, PLAN_SYSTEM, EXECUTE_SYSTEM, REWRITE_SYSTEM)).encode()).hexdigest()
# --------------------------------------------------------------------------------------------------------

_STOP = M._STOP


def content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def disclosure(note: str, spans: Sequence[Sequence[int]], payload: str) -> Tuple[float, float]:
    """(word share, sentence share) of the note that reaches the cloud through payload."""
    if not payload:
        return 0.0, 0.0
    note_words = content_words(note)
    sent = content_words(payload)
    word_share = len(note_words & sent) / len(note_words) if note_words else 0.0
    covered = total = 0
    for s, e in spans:
        w = content_words(note[s:e])
        if not w:
            continue
        total += 1
        covered += len(w & sent) / len(w) >= COVER
    return word_share, (covered / total if total else 0.0)


_NUMBERING = re.compile(r"^\s*(?:[-*\u2022]|\(?\d+[.)]|q\d+[:.)])\s*", re.I)


def parse_subquestions(text: str, question: str) -> Tuple[List[str], bool]:
    """Up to MAX_SUBQ sub-questions from the cloud model's plan; (list, used_fallback)."""
    out = []
    for line in text.splitlines():
        line = _NUMBERING.sub("", line).strip().strip('"').strip()
        if len(line) >= 6 and line.lower() not in {q.lower() for q in out}:
            out.append(line)
        if len(out) == MAX_SUBQ:
            break
    return (out, False) if out else ([question], True)


def p4_payload(subqs: Sequence[str], answers: Sequence[str]) -> str:
    """What the cloud model sees when it combines: its own sub-questions and the local answers."""
    return "Facts from the patient's record:\n" + "\n".join(f"- {q} {a}" for q, a in zip(subqs, answers))


def p4_disclosed(answers: Sequence[str]) -> str:
    """The patient-derived part of the P4 payload: the local answers (the sub-questions came from the cloud)."""
    return "\n".join(answers)


def qa_messages(context: str, question: str) -> List[Dict[str, str]]:
    return M.chat_messages(context, question)


def plan_messages(question: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": f"Clinician's question: {question}"}]


def execute_messages(note: str, subq: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": EXECUTE_SYSTEM}, {"role": "user", "content": f"Patient record:\n{note}\n\nQuestion: {subq}"}]


def rewrite_messages(note: str, question: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": f"Patient record:\n{note}\n\nQuestion: {question}"}]


def escalate(local_answer: str, cut_answer: str) -> bool:
    """P5: send the whole note when the cloud's cut-note answer and the local full-note answer disagree."""
    return C.squad_f1(cut_answer, local_answer) < ESCALATE_BELOW


# ---- engines ------------------------------------------------------------------------------------------

class StubChat:
    """Dry runs only: deterministic text built from the prompt, so every stage has realistic plumbing."""

    def __init__(self, reader: str):
        self.identity = {"engine": "stub", "reader": reader, "revision": None}

    def generate(self, batch: Sequence[List[Dict[str, str]]], max_new_tokens: int) -> List[str]:
        out = []
        for msgs in batch:
            system, user = msgs[0]["content"], msgs[-1]["content"]
            if system == PLAN_SYSTEM:
                q = user.split(":", 1)[-1].strip()
                words = [w for w in re.findall(r"[A-Za-z]+", q) if len(w) > 3][:3] or ["history"]
                out.append("\n".join(f"{i + 1}. What does the record say about {w.lower()}?" for i, w in enumerate(words)))
            elif system in (EXECUTE_SYSTEM, REWRITE_SYSTEM):
                record, q = user.split("\n\nQuestion: ", 1)
                record = record.replace("Patient record:\n", "")
                qw = content_words(q)
                sents = [t for _, _, t in C.split_sentences(record)]
                hits = [t for t in sents if content_words(t) & qw] or ["not stated"]
                out.append(" ".join(hits[: (1 if system == EXECUTE_SYSTEM else 2)]))
            else:
                context = user.split("\n\nQuestion:", 1)[0]
                out.append(" ".join(context.split()[:12]))
        return out


class ChatEngine:
    """Hugging Face, greedy, batched; loads like the menu study's HFEngine and takes any chat messages."""

    def __init__(self, reader: str, model_path: Optional[str] = None, batch_size: int = 16, awq_loader: str = "transformers"):
        self.inner = M.HFEngine(reader, model_path, batch_size, awq_loader)
        self.identity = dict(self.inner.identity)

    def generate(self, batch: Sequence[List[Dict[str, str]]], max_new_tokens: int) -> List[str]:
        tok, model, torch, bs = self.inner.tok, self.inner.model, self.inner.torch, self.inner.batch_size
        out: List[str] = []
        for start in range(0, len(batch), bs):
            chunk = batch[start:start + bs]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                ids = [t for t in row.tolist() if t != tok.pad_token_id]
                out.append(tok.decode(ids, skip_special_tokens=True).strip())
        return out


def make_chat(reader: str, dry_run: bool, model_path: Optional[str] = None, batch_size: int = 16, awq_loader: str = "transformers"):
    if reader not in M.READERS or M.READERS[reader].get("hosted"):
        raise SystemExit(f"{reader!r} is not an open reader this study can load")
    if dry_run:
        return StubChat(reader)
    return ChatEngine(reader, model_path, batch_size, awq_loader)

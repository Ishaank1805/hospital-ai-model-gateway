"""Task-conditioned extractive selection, retaining original sentence offsets."""
import math
from pathlib import Path
import re

from .contracts import SelectionResult, Span, validate_spans


def sentence_spans(text: str) -> list[Span]:
    boundaries = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9\[])")
    start, spans = 0, []
    for match in list(boundaries.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        prefix = text[start:end]
        # Titles and clinical abbreviations do not end a sentence.
        if match and not "\n" in match.group() and re.search(r"\b(?:Dr|Mr|Mrs|Ms|Prof|vs|e\.g|i\.e)\.$", prefix):
            continue
        left, right = len(prefix) - len(prefix.lstrip()), len(prefix.rstrip())
        if right > left:
            spans.append(Span(start + left, start + right))
        start = match.end() if match else len(text)
    return spans


def select_ranked(note, spans, scores, token_counter, token_budget, threshold=0.5, max_sentences=8, method="ranked"):
    if type(token_budget) is not int or token_budget <= 0:
        raise ValueError("token_budget must be a positive integer")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1 or max_sentences <= 0:
        raise ValueError("Invalid selection parameters")
    validate_spans(spans, len(note))
    if len(spans) != len(scores) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Scores must match spans and be finite probabilities")
    selected = []
    for span, score in sorted(zip(spans, scores), key=lambda pair: (-pair[1], pair[0].start)):
        if score < threshold or len(selected) >= max_sentences:
            continue
        candidate = sorted(selected + [(span, score)])
        text = "\n".join(note[s.start:s.end] for s, _ in candidate)
        if token_counter(text) <= token_budget:
            selected = candidate
    text = "\n".join(note[s.start:s.end] for s, _ in selected)
    return SelectionResult(text, [s for s, _ in selected], [v for _, v in selected], method,
                           token_counter(text), {"is_empty": not bool(text), "budget_exceeded": False,
                                                 "candidates": len(spans), "threshold": threshold})


class FullSelector:
    name = "full_note"

    def __init__(self, token_counter):
        self.token_counter = token_counter

    def select(self, note, question, task, token_budget):
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("token_budget must be positive")
        tokens = self.token_counter(note)
        return SelectionResult(note, [Span(0, len(note))] if note else [], [1.0] if note else [], self.name,
                               tokens, {"is_empty": not bool(note), "budget_exceeded": tokens > token_budget})


class LexicalSelector:
    name = "lexical"

    def __init__(self, token_counter):
        self.token_counter = token_counter

    def select(self, note, question, task, token_budget):
        words = set(re.findall(r"\b[a-z]{3,}\b", question.lower()))
        spans = sentence_spans(note)
        scores = [len(words & set(re.findall(r"\b[a-z]{3,}\b", note[s.start:s.end].lower()))) / max(len(words), 1) for s in spans]
        return select_ranked(note, spans, scores, self.token_counter, token_budget, threshold=0.01, method=self.name)


class LayaSelector:
    name = "laya"

    def __init__(self, token_counter, agent=None, model_path=None, threshold=0.5, max_len=1024, thermal_guard=None, device="cpu"):
        self.token_counter = token_counter
        self.threshold = threshold
        self.max_len = max_len
        self.thermal_guard = thermal_guard
        self.require_cuda = device == "cuda"
        if agent is None:
            import laya
            if model_path is None:
                raise ValueError("Supply a pinned local Laya checkpoint path")
            agent = laya.load(str(model_path), device=device)
            agent.cfg["max_len"] = max_len
        self.agent = agent
        if self.require_cuda and hasattr(agent, "device") and str(agent.device) != "cuda" and not str(agent.device).startswith("cuda:"):
            raise RuntimeError("Laya failed to load on the requested CUDA device")
        self.max_len = min(max_len, getattr(agent, "cfg", {}).get("max_len", max_len))

    def _score(self, state):
        if self.thermal_guard:
            self.thermal_guard.before_step()
        question = {"type": "noul", "instructions": "Does the candidate sentence provide clinical evidence needed to answer the task question?",
                    "criteria": {"true": "The candidate supports the requested clinical answer.",
                                 "false": "The candidate is unrelated or only administrative information."}}
        # Upstream silently truncates state; check the actual serialized sequence first.
        if hasattr(self.agent, "tok"):
            from laya.common import build_sequence
            internal = self.agent._to_internal(question)
            sequence, _ = build_sequence(self.agent.tok, state, internal, max_len=1000000,
                                         head_max_len=self.agent.cfg.get("head_max_len", 192))
            if len(sequence) > self.max_len:
                raise ValueError(f"Laya state would truncate ({len(sequence)} > {self.max_len})")
        result = self.agent.predict(state, {"relevant": question})
        if self.require_cuda and getattr(self.agent, "cpu_fallback_count", 0):
            raise RuntimeError("GPU out of memory caused CPU fallback; refusing a GPU benchmark measurement")
        answer = result.get("answers", {}).get("relevant", {})
        score = answer.get("noul")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Missing or invalid Laya relevance answer")
        return float(score), result.get("usage", {}).get("input_tokens", 0)

    def select(self, note, question, task, token_budget):
        spans = sentence_spans(note)
        scores, scoring_tokens = [], 0
        for index, span in enumerate(spans):
            state = {"task": task, "question": question, "candidate": note[span.start:span.end]}
            score, used = self._score(state)
            scores.append(score)
            scoring_tokens += used
        result = select_ranked(note, spans, scores, self.token_counter, token_budget, self.threshold, method=self.name)
        result.metadata.update({"scoring_input_tokens": scoring_tokens, "all_spans": [[s.start, s.end] for s in spans],
                                "all_scores": scores, "max_len": self.max_len})
        return result


class PubMedBertSelector:
    name = "pubmedbert_fresh"

    def __init__(self, checkpoint, token_counter):
        path = Path(checkpoint)
        if not any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")):
            raise FileNotFoundError(f"Missing trained PubMedBERT weights at {path}; refusing an unfitted fallback")
        import json
        if (path / "model.safetensors.index.json").is_file():
            files = sorted(set(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].values()))
        else:
            files = ["model.safetensors"] if (path / "model.safetensors").is_file() else ["pytorch_model.bin"]
        shapes = {}
        for filename in files:
            if filename.endswith(".safetensors"):
                from safetensors import safe_open
                with safe_open(path / filename, framework="pt", device="cpu") as weights:
                    for key in ("classifier.weight", "classifier.bias"):
                        if key in weights.keys():
                            shapes[key] = weights.get_slice(key).get_shape()
            else:
                import torch
                weights = torch.load(path / filename, map_location="cpu", weights_only=True)
                shapes.update({key: list(weights[key].shape) for key in ("classifier.weight", "classifier.bias") if key in weights})
        if (len(shapes.get("classifier.weight", [])) != 2 or shapes["classifier.weight"][0] != 2 or shapes.get("classifier.bias") != [2]):
            raise ValueError("Checkpoint is missing a compatible trained two-label classifier")
        from baselines.pubmedbert import TaskConditionedTextSelector
        self.selector = TaskConditionedTextSelector(model_name=str(path), device="cpu")
        self.token_counter = token_counter

    def select(self, note, question, task, token_budget):
        raw = self.selector.select_evidence(note, question, task, token_budget=token_budget, fallback_to_full_note=False)
        spans = [Span(*span) for span in raw["selected_spans"]]
        return SelectionResult(raw["selected_context"], spans, raw["selected_sentence_scores"], self.name,
                               self.token_counter(raw["selected_context"]),
                               {"is_empty": raw["is_empty"], "budget_exceeded": self.token_counter(raw["selected_context"]) > token_budget})

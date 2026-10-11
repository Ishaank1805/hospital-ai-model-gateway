"""
Task-Conditioned Clinical Text Selector Model Architecture.
Employs a pretrained clinical encoder (e.g. PubMedBERT) with a token classification head
to assign task-conditioned relevance scores and extract supporting evidence spans.
"""

import re
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Optional
from transformers import AutoModelForTokenClassification, AutoTokenizer

class TaskConditionedTextSelector(nn.Module):
    def __init__(
        self,
        model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        num_labels: int = 2,
        pos_weight: float = 2.5,
        device: Optional[str] = None
    ):
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.pos_weight = pos_weight

        from pathlib import Path
        local_only = Path(model_name).exists()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.encoder = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            local_files_only=local_only
        )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

        # Loss function with class weighting and ignore index
        weights = torch.tensor([1.0, self.pos_weight], dtype=torch.float, device=self.device)
        self.loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        logits = outputs.logits  # (batch_size, seq_len, 2)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))

        return {
            "loss": loss,
            "logits": logits
        }

    @torch.no_grad()
    def select_evidence(
        self,
        note: str,
        question: str,
        task: str = "Question Answering",
        threshold: float = 0.5,
        token_budget: Optional[int] = None,
        fallback_to_full_note: bool = False,
        max_sentences: int = 8,
        min_fallback_score: float = 0.15
    ) -> Dict[str, Any]:
        """
        Rank complete source sentences using token-level selector probabilities.

        Selecting complete sentences avoids fragmented clinical facts (e.g. a
        diagnosis without its negation, a value without its units, or a treatment
        without its outcome). Sentence ranking is task-conditioned by the query.
        The optional token budget is enforced using the model tokenizer.
        """
        self.eval()
        query = f"Task: {task}. {question}"
        encoding = self.tokenizer(
            query,
            note,
            truncation=True,
            max_length=512,
            padding="longest",
            return_offsets_mapping=True,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.encoder(
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
            token_type_ids=encoding.get("token_type_ids")
        )
        probs = torch.softmax(outputs.logits.squeeze(0), dim=-1)[:, 1].detach().cpu().tolist()
        offsets = encoding["offset_mapping"].squeeze(0).cpu().tolist()
        sequence_ids = encoding.sequence_ids(0)

        # Keep note-token scores aligned to character offsets in the original note.
        note_tokens = []
        max_scored_char = 0
        for idx, seq_id in enumerate(sequence_ids):
            if seq_id != 1:
                continue
            start_char, end_char = offsets[idx]
            if start_char < end_char:
                note_tokens.append((start_char, end_char, float(probs[idx])))
                max_scored_char = max(max_scored_char, end_char)

        # Sentence candidates preserve exact original character offsets.
        # Use boundary pattern that protects decimal points (e.g. 0.5 mm, 1.25 mg) and titles (Dr., Mr., etc.)
        boundary_pattern = re.compile(r"\n+|(?:(?<=[.!?])(?<!\d\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bvs\.)\s+(?=[A-Z0-9\[]))")
        sentence_matches = []
        last_end = 0
        for match in boundary_pattern.finditer(note):
            start = last_end
            end = match.start()
            chunk = note[start:end]
            left = len(chunk) - len(chunk.lstrip())
            right = len(chunk.rstrip())
            if right > left:
                s, e = start + left, start + right
                text = note[s:e]
                if len(text.strip()) >= 8:
                    sentence_matches.append((s, e, text))
            last_end = match.end()
        if last_end < len(note):
            chunk = note[last_end:]
            left = len(chunk) - len(chunk.lstrip())
            right = len(chunk.rstrip())
            if right > left:
                s, e = last_end + left, last_end + right
                text = note[s:e]
                if len(text.strip()) >= 8:
                    sentence_matches.append((s, e, text))

        candidates = []
        for s, e, text in sentence_matches:

            scores = [score for ts, te, score in note_tokens if max(ts, s) < min(te, e)]
            if not scores:
                continue
            # Top-quartile mean emphasizes relevant clinical tokens while retaining
            # a penalty for sentences containing substantial irrelevant material.
            scores.sort(reverse=True)
            top_n = max(1, (len(scores) + 3) // 4)
            top_mean = sum(scores[:top_n]) / top_n
            overall_mean = sum(scores) / len(scores)
            sentence_score = 0.7 * top_mean + 0.3 * overall_mean
            token_cost = len(self.tokenizer.encode(text, add_special_tokens=False))
            candidates.append({
                "start": s, "end": e, "text": text, "score": sentence_score,
                "token_cost": token_cost
            })

        # Rank by confidence, with a deterministic source-order tie break.
        ranked = sorted(candidates, key=lambda c: (-c["score"], c["start"]))
        eligible = [c for c in ranked if c["score"] >= threshold]
        used_fallback_sentence = False
        if not eligible and ranked and ranked[0]["score"] >= min_fallback_score:
            eligible = [ranked[0]]
            used_fallback_sentence = True

        selected = []
        used_tokens = 0
        for cand in eligible:
            if len(selected) >= max(1, max_sentences):
                break
            cost = cand["token_cost"]
            if token_budget is not None and selected and used_tokens + cost > token_budget:
                continue
            if token_budget is not None and not selected and cost > token_budget:
                # Preserve at least one complete sentence even when it slightly
                # exceeds the requested budget; never silently return no evidence.
                pass
            selected.append(cand)
            used_tokens += cost

        selected.sort(key=lambda c: c["start"])
        selected_spans = [(c["start"], c["end"]) for c in selected]
        extracted_chunks = [note[s:e].strip() for s, e in selected_spans]
        selected_context = "\n".join(chunk for chunk in extracted_chunks if chunk)
        empty_selection = not bool(selected_context)

        fallback_applied = False
        if empty_selection and fallback_to_full_note:
            selected_context = note
            fallback_applied = True

        orig_len = len(note)
        sel_len = len(selected_context)
        reduction_pct = max(0.0, (orig_len - sel_len) / max(1, orig_len)) * 100.0
        scored_token_count = len(note_tokens)
        return {
            "selected_context": selected_context,
            "selected_spans": selected_spans,
            "selected_sentence_scores": [round(c["score"], 4) for c in selected],
            "char_reduction_pct": round(reduction_pct, 2),
            "original_char_count": orig_len,
            "selected_char_count": sel_len,
            "selected_token_count": used_tokens,
            "spans_count": len(selected_spans),
            "is_empty": empty_selection,
            "fallback_applied": fallback_applied,
            "used_fallback_sentence": used_fallback_sentence,
            "mean_token_confidence": round(sum(t[2] for t in note_tokens) / max(scored_token_count, 1), 4),
            "note_truncated_for_model": max_scored_char < len(note.rstrip()),
            "scored_note_char_count": max_scored_char
        }

    @torch.no_grad()
    def select_spans(
        self,
        note: str,
        question: str,
        task: str = "Question Answering",
        threshold: float = 0.5,
        fallback_to_full_note: bool = False
    ) -> Tuple[str, List[Tuple[int, int]]]:
        """Convenience method returning (selected_context, selected_spans)."""
        res = self.select_evidence(note, question, task=task, threshold=threshold, fallback_to_full_note=fallback_to_full_note)
        return res["selected_context"], res["selected_spans"]

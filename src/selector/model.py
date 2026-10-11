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
        min_fallback_score: float = 0.15,
        window_stride: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Rank complete source sentences across the entire note using
        overlapping-window token-level selector probabilities.

        Selecting complete sentences avoids fragmented clinical facts (e.g. a
        diagnosis without its negation, a value without its units, or a treatment
        without its outcome). Sentence ranking is task-conditioned by the query.
        Long clinical notes exceeding the 512-token ceiling are evaluated via
        overlapping windows to prevent truncation of distant evidence.
        The optional token budget is enforced using the model tokenizer.
        """
        self.eval()
        query = f"Task: {task}. {question}"
        query_enc = self.tokenizer(query, add_special_tokens=False)
        query_ids = query_enc["input_ids"]
        q_len = len(query_ids)
        max_note_tokens = max(64, 512 - q_len - 3)

        note_enc = self.tokenizer(note, add_special_tokens=False, return_offsets_mapping=True)
        note_ids = note_enc["input_ids"]
        note_offsets = note_enc["offset_mapping"]
        total_tokens = len(note_ids)

        if total_tokens == 0:
            return {
                "selected_context": note if fallback_to_full_note else "",
                "selected_spans": [(0, len(note))] if fallback_to_full_note else [],
                "selected_sentence_scores": [],
                "char_reduction_pct": 0.0,
                "original_char_count": len(note),
                "selected_char_count": len(note) if fallback_to_full_note else 0,
                "selected_token_count": 0,
                "spans_count": 1 if fallback_to_full_note else 0,
                "is_empty": not fallback_to_full_note,
                "fallback_applied": fallback_to_full_note,
                "used_fallback_sentence": False,
                "mean_token_confidence": 0.0,
                "note_truncated_for_model": False,
                "scored_note_char_count": 0,
                "windows_evaluated": 0
            }

        # Determine sliding windows
        if total_tokens <= max_note_tokens:
            windows = [(0, total_tokens)]
        else:
            stride = window_stride if window_stride is not None else max_note_tokens // 2
            stride = max(32, min(stride, max_note_tokens))
            windows = []
            st = 0
            while st < total_tokens:
                en = min(st + max_note_tokens, total_tokens)
                windows.append((st, en))
                if en >= total_tokens:
                    break
                st += stride

        # Construct batch of window sequences
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id or 0

        batch_input_ids = []
        batch_attention_mask = []
        batch_token_type_ids = []

        for w_st, w_en in windows:
            win_ids = note_ids[w_st:w_en]
            inp_ids = [cls_id] + query_ids + [sep_id] + win_ids + [sep_id]
            batch_input_ids.append(inp_ids)
            batch_attention_mask.append([1] * len(inp_ids))
            batch_token_type_ids.append([0] * (1 + q_len + 1) + [1] * (len(win_ids) + 1))

        # Pad to max length in this batch
        max_batch_len = max(len(ids) for ids in batch_input_ids)
        padded_input_ids = [ids + [pad_id] * (max_batch_len - len(ids)) for ids in batch_input_ids]
        padded_attention_mask = [mask + [0] * (max_batch_len - len(mask)) for mask in batch_attention_mask]
        padded_token_type_ids = [types + [0] * (max_batch_len - len(types)) for types in batch_token_type_ids]

        t_input_ids = torch.tensor(padded_input_ids, dtype=torch.long, device=self.device)
        t_attention_mask = torch.tensor(padded_attention_mask, dtype=torch.long, device=self.device)
        t_token_type_ids = torch.tensor(padded_token_type_ids, dtype=torch.long, device=self.device)

        outputs = self.encoder(
            input_ids=t_input_ids,
            attention_mask=t_attention_mask,
            token_type_ids=t_token_type_ids
        )
        batch_probs = torch.softmax(outputs.logits, dim=-1)[:, :, 1]

        # Aggregate token scores across windows using max pooling
        token_scores = {}
        for b_idx, (w_st, w_en) in enumerate(windows):
            win_len = w_en - w_st
            win_p = batch_probs[b_idx, 1 + q_len + 1 : 1 + q_len + 1 + win_len].detach().cpu().tolist()
            for offset_i, p in enumerate(win_p):
                g_idx = w_st + offset_i
                token_scores.setdefault(g_idx, []).append(float(p))

        note_tokens = []
        max_scored_char = 0
        for idx in range(total_tokens):
            sc, ec = note_offsets[idx]
            if sc < ec:
                p = max(token_scores[idx]) if idx in token_scores else 0.0
                note_tokens.append((sc, ec, p))
                max_scored_char = max(max_scored_char, ec)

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

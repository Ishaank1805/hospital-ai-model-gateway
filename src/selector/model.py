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
        fallback_to_full_note: bool = False
    ) -> Dict[str, Any]:
        """
        Inference method: predicts task-conditioned evidence spans and constructs selected context.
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

        logits = outputs.logits.squeeze(0)  # (seq_len, 2)
        probs = torch.softmax(logits, dim=-1)[:, 1]  # Prob of label 1 (SELECT)

        offsets = encoding["offset_mapping"].squeeze(0).cpu().tolist()
        sequence_ids = encoding.sequence_ids(0)

        # Identify selected character ranges in note
        selected_ranges: List[Tuple[int, int]] = []
        token_scores: List[float] = []

        for idx, seq_id in enumerate(sequence_ids):
            if seq_id == 1:
                start_char, end_char = offsets[idx]
                score = probs[idx].item()
                token_scores.append(score)

                if score >= threshold and start_char < end_char:
                    selected_ranges.append((start_char, end_char))

        # Merge contiguous character ranges
        merged_spans: List[Tuple[int, int]] = []
        for start, end in selected_ranges:
            if not merged_spans:
                merged_spans.append((start, end))
            else:
                prev_start, prev_end = merged_spans[-1]
                if start <= prev_end + 3:  # Merge close/adjacent tokens
                    merged_spans[-1] = (prev_start, max(prev_end, end))
                else:
                    merged_spans.append((start, end))

        # Extract selected text spans in original source order
        extracted_chunks = [note[s:e].strip() for s, e in merged_spans if len(note[s:e].strip()) > 0]
        empty_selection = (len(extracted_chunks) == 0)

        if empty_selection:
            selected_context = note if fallback_to_full_note else ""
            fallback_applied = fallback_to_full_note
        else:
            selected_context = "\n".join(extracted_chunks)
            fallback_applied = False

        orig_len = len(note)
        sel_len = len(selected_context)
        reduction_pct = max(0.0, (orig_len - sel_len) / max(1, orig_len)) * 100.0

        return {
            "selected_context": selected_context,
            "selected_spans": merged_spans,
            "char_reduction_pct": round(reduction_pct, 2),
            "original_char_count": orig_len,
            "selected_char_count": sel_len,
            "spans_count": len(merged_spans),
            "is_empty": empty_selection,
            "fallback_applied": fallback_applied,
            "mean_token_confidence": round(sum(token_scores) / max(len(token_scores), 1), 4) if token_scores else 0.0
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

"""
PyTorch Dataset for Task-Conditioned Clinical Evidence Selection.
Tokenizes (question, note) pairs and aligns gold evidence character spans
into binary token classification labels (1: SELECT, 0: DISCARD, -100: IGNORE).
"""

import json
import torch
from typing import List, Dict, Any, Optional
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

class TaskConditionedClinicalDataset(Dataset):
    def __init__(
        self,
        data_file: str,
        tokenizer: PreTrainedTokenizerFast,
        max_length: int = 512,
        task_prefix: bool = True
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.task_prefix = task_prefix
        self.records = []

        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line.strip()))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        task_name = rec.get("task", "Clinical Task")
        question = rec["question"]
        note = rec["note"]
        gold_spans = rec.get("gold_spans", [])

        # Construct query with task prefix
        query = f"Task: {task_name}. {question}" if self.task_prefix else question

        # Tokenize pair: (query, note)
        encoding = self.tokenizer(
            query,
            note,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding.get("token_type_ids", torch.zeros_like(input_ids)).squeeze(0)
        offsets = encoding["offset_mapping"].squeeze(0)

        # Build token classification labels
        labels = torch.full((self.max_length,), -100, dtype=torch.long)
        sequence_ids = encoding.sequence_ids(0)

        for token_idx, seq_id in enumerate(sequence_ids):
            # sequence_id == 1 corresponds strictly to the clinical note tokens
            if seq_id == 1:
                start_char, end_char = offsets[token_idx].tolist()
                if start_char == end_char:
                    # Special token or empty offset
                    labels[token_idx] = -100
                    continue

                # Check overlap with any gold evidence span in note
                is_evidence = False
                for span_start, span_end in gold_spans:
                    # Token overlaps span if max(start1, start2) < min(end1, end2)
                    if max(start_char, span_start) < min(end_char, span_end):
                        is_evidence = True
                        break

                labels[token_idx] = 1 if is_evidence else 0
            else:
                # Query, special tokens, or padding
                labels[token_idx] = -100

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
        if "token_type_ids" in encoding:
            item["token_type_ids"] = token_type_ids

        return item

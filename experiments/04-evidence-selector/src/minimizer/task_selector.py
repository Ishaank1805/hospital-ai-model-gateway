"""
Task-Conditioned Clinical Evidence Minimizer.
Provides learned task-conditioned context selection for the Hospital AI Gateway,
with seamless fallback to lexical and rule-based minimization.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from src.minimizer.section_extractor import extract_clinical_sections


class TaskConditionedMinimizer:
    def __init__(
        self,
        checkpoint_dir: Optional[str] = "checkpoints/task_selector",
        fallback_to_rules: bool = True,
        device: Optional[str] = None
    ):
        self.checkpoint_dir = checkpoint_dir
        self.fallback_to_rules = fallback_to_rules
        self.device = device
        self.model = None

        if checkpoint_dir and Path(checkpoint_dir).exists():
            try:
                from src.selector.model import TaskConditionedTextSelector
                self.model = TaskConditionedTextSelector(
                    model_name=checkpoint_dir,
                    device=device
                )
                print(f"[TaskSelector] Loaded trained selector from {checkpoint_dir}")
            except Exception as e:
                print(f"[TaskSelector] Warning: Failed to load checkpoint: {e}")
                self.model = None

    def is_available(self) -> bool:
        """Returns True if the neural selector model is loaded and ready."""
        return self.model is not None

    def minimize_for_task(
        self,
        clinical_note: str,
        task_query: str,
        task_category: str = "Question Answering",
        threshold: float = 0.5,
        token_budget: Optional[int] = None,
        max_sentences: int = 8
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Extracts task-conditioned minimal clinical evidence context.
        Uses overlapping-window sentence ranking if neural model is available;
        falls back to deterministic section extraction otherwise.
        """
        if self.model is not None:
            res = self.model.select_evidence(
                note=clinical_note,
                question=task_query,
                task=task_category,
                threshold=threshold,
                token_budget=token_budget,
                max_sentences=max_sentences
            )
            metadata = {
                "selector_type": "neural_task_conditioned",
                "reduction_pct": res["char_reduction_pct"],
                "selected_token_count": res.get("selected_token_count", 0),
                "spans_count": res["spans_count"],
                "confidence": res["mean_token_confidence"],
                "used_fallback_sentence": res.get("used_fallback_sentence", False),
                "sentence_scores": res.get("selected_sentence_scores", []),
                "is_empty": res.get("is_empty", False)
            }
            return res["selected_context"], metadata

        # Fallback to rule-based section minimizer
        minimized, meta = extract_clinical_sections(clinical_note)
        meta["selector_type"] = "rule_based_section_extractor"
        return minimized, meta

    def select_spans(
        self,
        note: str,
        question: str,
        task: str = "Question Answering",
        threshold: float = 0.5,
        fallback_to_full_note: bool = False
    ) -> Tuple[str, List[Tuple[int, int]]]:
        """Convenience method returning (selected_context, selected_spans)."""
        if self.model is not None:
            return self.model.select_spans(
                note=note,
                question=question,
                task=task,
                threshold=threshold,
                fallback_to_full_note=fallback_to_full_note
            )
        minimized, _ = extract_clinical_sections(note)
        return minimized, [(0, len(minimized))]

    def select_evidence(
        self,
        note: str,
        question: str,
        task: str = "Question Answering",
        threshold: float = 0.5,
        token_budget: Optional[int] = None,
        fallback_to_full_note: bool = False,
        max_sentences: int = 8
    ) -> Dict[str, Any]:
        """Full evidence extraction dictionary interface."""
        if self.model is not None:
            return self.model.select_evidence(
                note=note,
                question=question,
                task=task,
                threshold=threshold,
                token_budget=token_budget,
                fallback_to_full_note=fallback_to_full_note,
                max_sentences=max_sentences
            )
        minimized, meta = extract_clinical_sections(note)
        return {
            "selected_context": minimized,
            "selected_spans": [(0, len(minimized))],
            "char_reduction_pct": meta.get("char_reduction_pct", 0.0),
            "spans_count": 1,
            "mean_token_confidence": 0.0,
            "is_empty": False,
            "fallback_applied": False,
            "selector_type": "rule_based_section_extractor"
        }

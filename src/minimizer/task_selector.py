"""
Task-Conditioned Clinical Evidence Minimizer.
Provides learned task-conditioned context selection for the Hospital AI Gateway,
with seamless fallback to lexical and rule-based minimization.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from src.minimizer.section_extractor import extract_clinical_sections

class TaskConditionedMinimizer:
    def __init__(
        self,
        checkpoint_dir: Optional[str] = "checkpoints/task_selector",
        fallback_to_rules: bool = True
    ):
        self.checkpoint_dir = checkpoint_dir
        self.fallback_to_rules = fallback_to_rules
        self.model = None

        if checkpoint_dir and Path(checkpoint_dir).exists():
            try:
                from src.selector.model import TaskConditionedTextSelector
                self.model = TaskConditionedTextSelector(model_name=checkpoint_dir)
                print(f"[TaskSelector] Loaded trained selector from {checkpoint_dir}")
            except Exception as e:
                print(f"[TaskSelector] Warning: Failed to load checkpoint: {e}")
                self.model = None

    def minimize_for_task(
        self,
        clinical_note: str,
        task_query: str,
        task_category: str = "Question Answering",
        threshold: float = 0.5
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Extracts task-conditioned minimal clinical evidence context.
        """
        if self.model is not None:
            res = self.model.select_evidence(
                note=clinical_note,
                question=task_query,
                task=task_category,
                threshold=threshold
            )
            metadata = {
                "selector_type": "neural_task_conditioned",
                "reduction_pct": res["char_reduction_pct"],
                "spans_count": res["spans_count"],
                "confidence": res["mean_token_confidence"]
            }
            return res["selected_context"], metadata

        # Fallback to rule-based section minimizer
        minimized, meta = extract_clinical_sections(clinical_note)
        meta["selector_type"] = "rule_based_section_extractor"
        return minimized, meta

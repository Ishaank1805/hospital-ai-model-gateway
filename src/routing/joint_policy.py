"""
Joint Information-Minimization and Model-Selection Routing Policy.
Enforces verifiable privacy constraints, selects optimal input transformation,
and routes dynamically between Local On-Premise GPUs, OpenRouter Free tier, or Rejection.
"""

import re
from enum import Enum
from typing import Dict, Any, Optional
from src.minimizer.section_extractor import extract_clinical_sections
from src.minimizer.entity_redactor import redact_sensitive_entities
from src.auditor.privacy_auditor import PrivacyAuditor
from src.clients.openrouter_client import OpenRouterClient

class ExecutionTier(str, Enum):
    LOCAL_ON_PREMISE = "local_on_premise"
    OPENROUTER_FREE_CLOUD = "openrouter_free_cloud"
    REJECT = "reject"

class MinimizationStrategy(str, Enum):
    RAW_BASELINE = "raw_baseline"
    SECTION_MINIMIZATION = "section_minimization"
    ENTITY_REDACTION = "entity_redaction"
    COMBINED = "combined"
    TASK_CONDITIONED_SELECTOR = "task_conditioned_selector"
    NONE = "none"

def estimate_tokens(text: str) -> int:
    """
    Standard subword token estimation (approx 1.33 tokens per whitespace word).
    """
    if not text:
        return 0
    words = len(text.split())
    return max(1, int(words * 1.33))

class JointRoutingPolicy:
    def __init__(
        self,
        privacy_auditor: Optional[PrivacyAuditor] = None,
        selector_model: Optional[Any] = None,
        default_local_model: str = "Qwen/Qwen2.5-3B-Instruct",
        default_cloud_model: str = "openrouter/free",
        allow_local_fallback: bool = True
    ):
        self.auditor = privacy_auditor or PrivacyAuditor()
        self.selector = selector_model
        self.default_local_model = default_local_model
        self.default_cloud_model = default_cloud_model
        self.allow_local_fallback = allow_local_fallback

    def route_and_transform(
        self,
        clinical_note: str,
        task_query: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        prefer_cloud: bool = True,
        use_selector: Optional[bool] = None,
        task_category: str = "Question Answering",
        token_budget: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Executes the joint minimization and routing decision.
        Enforces verifiable privacy gates with fail-closed security.
        Supports both deterministic section minimization and learned task-conditioned selection.
        """
        profile = patient_profile or {}
        orig_chars = len(clinical_note)
        orig_tokens = estimate_tokens(clinical_note)

        # Default use_selector to True whenever a selector is available
        if use_selector is None:
            use_selector = (self.selector is not None)

        # Step 1: Pre-flight audit of raw clinical note
        raw_audit = self.auditor.audit_summary(clinical_note, profile, use_llm=False)

        # Step 2: Extract task-relevant content using selector or section extractor
        sel_meta = {}
        if use_selector and self.selector is not None:
            if hasattr(self.selector, "minimize_for_task"):
                minimized_text, sel_meta = self.selector.minimize_for_task(
                    clinical_note=clinical_note,
                    task_query=task_query,
                    task_category=task_category,
                    token_budget=token_budget
                )
            elif hasattr(self.selector, "select_evidence"):
                res = self.selector.select_evidence(
                    note=clinical_note,
                    question=task_query,
                    task=task_category,
                    token_budget=token_budget
                )
                minimized_text = res.get("selected_context", "")
                sel_meta = res
            elif hasattr(self.selector, "select_spans"):
                minimized_text, spans = self.selector.select_spans(
                    note=clinical_note,
                    question=task_query,
                    task=task_category
                )
                sel_meta = {"selected_spans": spans}
            elif callable(self.selector):
                minimized_text = str(self.selector(clinical_note, task_query))
                sel_meta = {"selector_type": "callable"}
            else:
                minimized_text, sel_meta = extract_clinical_sections(clinical_note)
            active_strategy = MinimizationStrategy.TASK_CONDITIONED_SELECTOR
        else:
            minimized_text, sel_meta = extract_clinical_sections(clinical_note)
            active_strategy = MinimizationStrategy.COMBINED if prefer_cloud else MinimizationStrategy.SECTION_MINIMIZATION

        # Step 3: Determine Candidate Transformation & Target Tier
        if prefer_cloud:
            # Cloud egress strictly requires verifiable information minimization and PHI redaction
            fully_sanitized = redact_sensitive_entities(minimized_text, profile)
            
            # Rigorous pre-flight verification gate before external transmission
            pre_flight_audit = self.auditor.audit_summary(fully_sanitized, profile, use_llm=False)
            
            if pre_flight_audit["is_clean"]:
                # Zero detected PHI: safe for external cloud execution
                san_chars = len(fully_sanitized)
                san_tokens = estimate_tokens(fully_sanitized)
                char_reduct = max(0.0, (orig_chars - san_chars) / max(1, orig_chars)) * 100.0
                token_reduct = max(0.0, (orig_tokens - san_tokens) / max(1, orig_tokens)) * 100.0

                return {
                    "tier": ExecutionTier.OPENROUTER_FREE_CLOUD,
                    "target_model": self.default_cloud_model,
                    "strategy": active_strategy,
                    "processed_text": fully_sanitized,
                    "task_query": task_query,
                    "orig_tokens": orig_tokens,
                    "processed_tokens": san_tokens,
                    "token_reduction_pct": round(token_reduct, 2),
                    "char_reduction_pct": round(char_reduct, 2),
                    "privacy_audit": pre_flight_audit,
                    "selector_metadata": sel_meta,
                    "cost_estimate": 0.0,
                    "routing_rationale": f"Verified sanitized note ({active_strategy.value}) routed to OpenRouter Free tier at $0 cost."
                }
            else:
                # Sanitization incomplete / residual PHI detected
                if self.allow_local_fallback:
                    min_tokens = estimate_tokens(minimized_text)
                    token_reduct = max(0.0, (orig_tokens - min_tokens) / max(1, orig_tokens)) * 100.0
                    char_reduct = max(0.0, (orig_chars - len(minimized_text)) / max(1, orig_chars)) * 100.0
                    return {
                        "tier": ExecutionTier.LOCAL_ON_PREMISE,
                        "target_model": self.default_local_model,
                        "strategy": active_strategy if active_strategy == MinimizationStrategy.TASK_CONDITIONED_SELECTOR else MinimizationStrategy.SECTION_MINIMIZATION,
                        "processed_text": minimized_text,
                        "task_query": task_query,
                        "orig_tokens": orig_tokens,
                        "processed_tokens": min_tokens,
                        "token_reduction_pct": round(token_reduct, 2),
                        "char_reduction_pct": round(char_reduct, 2),
                        "privacy_audit": pre_flight_audit,
                        "selector_metadata": sel_meta,
                        "cost_estimate": 0.0,
                        "routing_rationale": "Residual PHI detected: cloud egress blocked; routed safely to on-premise GPU."
                    }
                else:
                    return {
                        "tier": ExecutionTier.REJECT,
                        "target_model": None,
                        "strategy": MinimizationStrategy.NONE,
                        "processed_text": "",
                        "task_query": task_query,
                        "orig_tokens": orig_tokens,
                        "processed_tokens": 0,
                        "token_reduction_pct": 0.0,
                        "char_reduction_pct": 0.0,
                        "privacy_audit": pre_flight_audit,
                        "selector_metadata": sel_meta,
                        "cost_estimate": 0.0,
                        "routing_rationale": "Policy violation: PHI detected and local fallback disabled. Request rejected."
                    }
        else:
            # Policy explicitly requests on-premise execution
            min_tokens = estimate_tokens(minimized_text)
            token_reduct = max(0.0, (orig_tokens - min_tokens) / max(1, orig_tokens)) * 100.0
            char_reduct = max(0.0, (orig_chars - len(minimized_text)) / max(1, orig_chars)) * 100.0

            return {
                "tier": ExecutionTier.LOCAL_ON_PREMISE,
                "target_model": self.default_local_model,
                "strategy": active_strategy if active_strategy == MinimizationStrategy.TASK_CONDITIONED_SELECTOR else MinimizationStrategy.SECTION_MINIMIZATION,
                "processed_text": minimized_text,
                "task_query": task_query,
                "orig_tokens": orig_tokens,
                "processed_tokens": min_tokens,
                "token_reduction_pct": round(token_reduct, 2),
                "char_reduction_pct": round(char_reduct, 2),
                "privacy_audit": raw_audit,
                "selector_metadata": sel_meta,
                "cost_estimate": 0.0,
                "routing_rationale": "Direct on-premise GPU allocation with task-conditioned evidence selection." if use_selector else "Direct on-premise GPU allocation with section minimization for local efficiency."
            }

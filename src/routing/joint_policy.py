"""
Joint Information-Minimization and Model-Selection Routing Policy.
Enforces verifiable privacy constraints, selects optimal input transformation,
and routes dynamically between Local On-Premise GPUs and OpenRouter Free tier.
"""

from enum import Enum
from typing import Dict, Any, Optional
from src.minimizer.section_extractor import extract_clinical_sections
from src.minimizer.entity_redactor import redact_sensitive_entities
from src.auditor.privacy_auditor import PrivacyAuditor
from src.clients.openrouter_client import OpenRouterClient

class ExecutionTier(str, Enum):
    LOCAL_ON_PREMISE = "local_on_premise"
    OPENROUTER_FREE_CLOUD = "openrouter_free_cloud"

class MinimizationStrategy(str, Enum):
    RAW_BASELINE = "raw_baseline"
    SECTION_MINIMIZATION = "section_minimization"
    ENTITY_REDACTION = "entity_redaction"
    COMBINED = "combined"

class JointRoutingPolicy:
    def __init__(
        self,
        privacy_auditor: Optional[PrivacyAuditor] = None,
        default_local_model: str = "Qwen/Qwen2.5-3B-Instruct",
        default_cloud_model: str = "openrouter/free"
    ):
        self.auditor = privacy_auditor or PrivacyAuditor()
        self.default_local_model = default_local_model
        self.default_cloud_model = default_cloud_model

    def route_and_transform(
        self,
        clinical_note: str,
        task_query: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        prefer_cloud: bool = True
    ) -> Dict[str, Any]:
        """
        Executes the joint minimization and routing decision.
        """
        profile = patient_profile or {}
        orig_len = len(clinical_note)

        # Step 1: Evaluate raw privacy risk
        raw_audit = self.auditor.audit_summary(clinical_note, profile, use_llm=False)
        has_phi = not raw_audit["is_clean"]

        # Step 2: Determine Candidate Transformation
        if prefer_cloud:
            # External cloud execution strictly requires verifiable de-identification
            minimized_sections, meta = extract_clinical_sections(clinical_note)
            fully_sanitized = redact_sensitive_entities(minimized_sections, profile)
            
            # Verify privacy guarantee before leaving on-premise boundary
            pre_flight_audit = self.auditor.audit_summary(fully_sanitized, profile, use_llm=False)
            
            if pre_flight_audit["is_clean"]:
                # Verified zero detected leakage: safe for openrouter/free
                reduct_pct = max(0.0, (orig_len - len(fully_sanitized)) / max(1, orig_len)) * 100.0
                return {
                    "tier": ExecutionTier.OPENROUTER_FREE_CLOUD,
                    "target_model": self.default_cloud_model,
                    "strategy": MinimizationStrategy.COMBINED,
                    "processed_text": fully_sanitized,
                    "task_query": task_query,
                    "token_reduction_pct": round(reduct_pct, 2),
                    "privacy_audit": pre_flight_audit,
                    "cost_estimate": 0.0,
                    "routing_rationale": "Verified sanitized note routed to OpenRouter Free tier at $0 cost."
                }
            else:
                # Sanitization incomplete: fail-safe route to on-premise GPU
                return {
                    "tier": ExecutionTier.LOCAL_ON_PREMISE,
                    "target_model": self.default_local_model,
                    "strategy": MinimizationStrategy.SECTION_MINIMIZATION,
                    "processed_text": minimized_sections,
                    "task_query": task_query,
                    "token_reduction_pct": round(meta["retention_ratio"] * 100, 2),
                    "privacy_audit": pre_flight_audit,
                    "cost_estimate": 0.0,
                    "routing_rationale": "Residual PHI detected: failed external gate, routed safely to on-premise GPU."
                }
        else:
            # Policy requests on-premise execution: optimize for throughput via section minimization
            minimized_sections, meta = extract_clinical_sections(clinical_note)
            reduct_pct = max(0.0, (orig_len - len(minimized_sections)) / max(1, orig_len)) * 100.0
            return {
                "tier": ExecutionTier.LOCAL_ON_PREMISE,
                "target_model": self.default_local_model,
                "strategy": MinimizationStrategy.SECTION_MINIMIZATION,
                "processed_text": minimized_sections,
                "task_query": task_query,
                "token_reduction_pct": round(reduct_pct, 2),
                "privacy_audit": raw_audit,
                "cost_estimate": 0.0,
                "routing_rationale": "Direct on-premise GPU allocation with section minimization for local efficiency."
            }

"""
Hospital AI Model Gateway Service.
Main entry point coordinating joint routing, information minimization,
auditing, and execution across local and cloud tiers.
"""

from typing import Dict, Any, Optional
from src.routing.joint_policy import JointRoutingPolicy, ExecutionTier
from src.clients.openrouter_client import OpenRouterClient
from src.clients.local_client import LocalModelClient
from src.auditor.privacy_auditor import PrivacyAuditor

class HospitalAIMetaway:
    def __init__(
        self,
        openrouter_client: Optional[OpenRouterClient] = None,
        local_client: Optional[LocalModelClient] = None,
        auditor: Optional[PrivacyAuditor] = None
    ):
        self.openrouter = openrouter_client or OpenRouterClient()
        self.local_client = local_client
        self.auditor = auditor or PrivacyAuditor(openrouter_client=self.openrouter)
        self.policy = JointRoutingPolicy(privacy_auditor=self.auditor)

    def process_request(
        self,
        clinical_note: str,
        task_query: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        prefer_cloud: bool = True
    ) -> Dict[str, Any]:
        """
        Processes clinical query through joint minimization and routing pipeline.
        """
        # Joint Policy Decision
        decision = self.policy.route_and_transform(
            clinical_note=clinical_note,
            task_query=task_query,
            patient_profile=patient_profile,
            prefer_cloud=prefer_cloud
        )

        tier = decision["tier"]
        prompt = f"Clinical Note:\n{decision['processed_text']}\n\nTask: {task_query}\n\nSummary:"
        system_prompt = "You are an expert clinical assistant. Provide an accurate, concise factual summary based strictly on the provided clinical note. Do not invent facts."

        if tier == ExecutionTier.OPENROUTER_FREE_CLOUD:
            exec_result = self.openrouter.complete(
                prompt=prompt,
                system_prompt=system_prompt,
                model=decision["target_model"]
            )
        else:
            if self.local_client is not None:
                exec_result = self.local_client.complete(
                    prompt=prompt,
                    system_prompt=system_prompt
                )
            else:
                exec_result = {
                    "text": "[Local execution placeholder: on-premise GPU model required]",
                    "model": decision["target_model"],
                    "latency_ms": 0.0,
                    "cost": 0.0,
                    "status": "deferred_local"
                }

        # Post-generation privacy audit of generated summary
        post_audit = self.auditor.audit_summary(
            generated_text=exec_result.get("text", ""),
            profile=patient_profile or {},
            use_llm=(tier == ExecutionTier.OPENROUTER_FREE_CLOUD)
        )

        return {
            "routing_decision": decision,
            "execution": exec_result,
            "post_generation_audit": post_audit
        }

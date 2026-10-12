"""
Hospital AI Model Gateway Service.
Main entry point coordinating joint routing, information minimization,
auditing, execution across local and cloud tiers, and immutable audit logging.
"""

import uuid
from typing import Dict, Any, Optional
from src.routing.joint_policy import JointRoutingPolicy, ExecutionTier
from src.clients.openrouter_client import OpenRouterClient
from src.clients.local_client import LocalModelClient
from src.auditor.privacy_auditor import PrivacyAuditor
from src.audit.audit_trail import AuditTrailLogger


class HospitalAIMetaway:
    def __init__(
        self,
        openrouter_client: Optional[OpenRouterClient] = None,
        local_client: Optional[LocalModelClient] = None,
        selector_minimizer: Optional[Any] = None,
        auditor: Optional[PrivacyAuditor] = None,
        audit_logger: Optional[AuditTrailLogger] = None,
        allow_local_fallback: bool = True,
        auto_init_selector: bool = True,
        selector_checkpoint: str = "checkpoints/task_selector"
    ):
        self.openrouter = openrouter_client or OpenRouterClient()
        self.local_client = local_client
        self.auditor = auditor or PrivacyAuditor(openrouter_client=self.openrouter)

        # Connect learned task-conditioned selector
        if selector_minimizer is not None:
            self.selector = selector_minimizer
        elif auto_init_selector:
            from src.minimizer.task_selector import TaskConditionedMinimizer
            self.selector = TaskConditionedMinimizer(checkpoint_dir=selector_checkpoint)
        else:
            self.selector = None

        self.policy = JointRoutingPolicy(
            privacy_auditor=self.auditor,
            selector_model=self.selector,
            allow_local_fallback=allow_local_fallback
        )
        self.audit_logger = audit_logger or AuditTrailLogger()

    def load_local_model(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        device: Optional[str] = None
    ) -> bool:
        """Explicitly loads on-premise local model client for GPU inference."""
        try:
            self.local_client = LocalModelClient(
                model_name=model_name,
                device=device,
                lazy_load=False
            )
            return self.local_client.is_available()
        except Exception as e:
            print(f"[HospitalAIGateway] Failed to load local model: {e}")
            return False

    def process_request(
        self,
        clinical_note: str,
        task_query: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        prefer_cloud: bool = True,
        use_selector: Optional[bool] = None,
        task_category: str = "Question Answering",
        token_budget: Optional[int] = None,
        execute_local_fallback: bool = True
    ) -> Dict[str, Any]:
        """
        Processes clinical query through joint minimization and routing pipeline
        with fail-closed validation and immutable audit trail logging.
        """
        request_id = f"req_{uuid.uuid4().hex[:12]}"

        # Step 1: Joint Policy Decision with integrated selector and task context
        decision = self.policy.route_and_transform(
            clinical_note=clinical_note,
            task_query=task_query,
            patient_profile=patient_profile,
            prefer_cloud=prefer_cloud,
            use_selector=use_selector,
            task_category=task_category,
            token_budget=token_budget
        )

        tier = decision["tier"]

        # Step 2: Handle Rejection
        if tier == ExecutionTier.REJECT:
            exec_result = {
                "text": "[REQUEST REJECTED: Clinical privacy policy violation]",
                "model": "none",
                "latency_ms": 0.0,
                "cost": 0.0,
                "status": "rejected"
            }
            post_audit = {"is_clean": False, "leaked_entities": ["policy_rejected"]}

            audit_entry = self.audit_logger.record_decision(
                request_id=request_id,
                routing_decision=decision,
                pre_audit=decision.get("privacy_audit", {}),
                post_audit=post_audit,
                execution_meta=exec_result
            )

            return {
                "request_id": request_id,
                "routing_decision": decision,
                "execution": exec_result,
                "post_generation_audit": post_audit,
                "audit_trail_entry": audit_entry
            }

        # Step 3: Model Execution
        prompt = f"Clinical Note:\n{decision['processed_text']}\n\nTask: {task_query}\n\nSummary:"
        system_prompt = "You are an expert clinical assistant. Provide an accurate, concise factual summary based strictly on the provided clinical note. Do not invent facts."

        if tier == ExecutionTier.OPENROUTER_FREE_CLOUD:
            exec_result = self.openrouter.complete(
                prompt=prompt,
                system_prompt=system_prompt,
                model=decision["target_model"]
            )
        else:
            # LOCAL_ON_PREMISE tier execution
            if self.local_client is not None:
                exec_result = self.local_client.complete(
                    prompt=prompt,
                    system_prompt=system_prompt
                )
            elif execute_local_fallback:
                # Attempt on-demand initialization if local model is required
                try:
                    self.local_client = LocalModelClient(
                        model_name=decision.get("target_model") or "Qwen/Qwen2.5-3B-Instruct",
                        lazy_load=False
                    )
                    exec_result = self.local_client.complete(
                        prompt=prompt,
                        system_prompt=system_prompt
                    )
                except Exception as e:
                    exec_result = {
                        "text": f"[Local execution failed: {e}]",
                        "model": decision["target_model"],
                        "latency_ms": 0.0,
                        "cost": 0.0,
                        "status": "error",
                        "error": str(e)
                    }
            else:
                exec_result = {
                    "text": "[Local execution placeholder: on-premise GPU model required]",
                    "model": decision["target_model"],
                    "latency_ms": 0.0,
                    "cost": 0.0,
                    "status": "deferred_local"
                }

        # Step 4: Post-generation privacy audit of generated summary
        post_audit = self.auditor.audit_summary(
            generated_text=exec_result.get("text", ""),
            profile=patient_profile or {},
            use_llm=(tier == ExecutionTier.OPENROUTER_FREE_CLOUD and exec_result.get("status") == "success")
        )

        # Step 5: Append to immutable audit trail
        audit_entry = self.audit_logger.record_decision(
            request_id=request_id,
            routing_decision=decision,
            pre_audit=decision.get("privacy_audit", {}),
            post_audit=post_audit,
            execution_meta=exec_result
        )

        return {
            "request_id": request_id,
            "routing_decision": decision,
            "execution": exec_result,
            "post_generation_audit": post_audit,
            "audit_trail_entry": audit_entry
        }

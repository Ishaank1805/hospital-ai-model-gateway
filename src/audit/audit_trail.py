"""
Immutable Audit Trail Logger for Clinical Gateway Decisions.
Records append-only cryptographically verifiable decision records.
"""

import os
import json
import time
import hashlib
from typing import Dict, Any, Optional

DEFAULT_AUDIT_LOG = "reports/gateway_audit_trail.jsonl"

class AuditTrailLogger:
    def __init__(self, log_path: str = DEFAULT_AUDIT_LOG):
        self.log_path = log_path
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        self.prev_hash = self._get_last_hash()

    def _get_last_hash(self) -> str:
        if not os.path.exists(self.log_path):
            return "GENESIS_BLOCK_00000000000000000000000000000000"
        last_line = ""
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last_line = line.strip()
        if not last_line:
            return "GENESIS_BLOCK_00000000000000000000000000000000"
        try:
            entry = json.loads(last_line)
            return entry.get("entry_hash", "GENESIS_BLOCK_00000000000000000000000000000000")
        except Exception:
            return "GENESIS_BLOCK_00000000000000000000000000000000"

    def record_decision(
        self,
        request_id: str,
        routing_decision: Dict[str, Any],
        pre_audit: Dict[str, Any],
        post_audit: Optional[Dict[str, Any]] = None,
        execution_meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Appends an immutable audit entry with hash chaining.
        """
        timestamp = time.time()
        record_payload = {
            "request_id": request_id,
            "timestamp": timestamp,
            "previous_entry_hash": self.prev_hash,
            "routing_decision": {
                "tier": str(routing_decision.get("tier")),
                "strategy": str(routing_decision.get("strategy")),
                "target_model": routing_decision.get("target_model"),
                "token_reduction_pct": routing_decision.get("token_reduction_pct"),
                "routing_rationale": routing_decision.get("routing_rationale")
            },
            "pre_flight_privacy_audit": pre_audit,
            "post_generation_privacy_audit": post_audit,
            "execution": execution_meta
        }

        serialized = json.dumps(record_payload, sort_keys=True)
        entry_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        record_payload["entry_hash"] = entry_hash

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record_payload) + "\n")

        self.prev_hash = entry_hash
        return record_payload

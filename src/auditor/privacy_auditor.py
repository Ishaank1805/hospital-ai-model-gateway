"""
Clinical Privacy Auditor.
Performs verification using rigorous prompt instructions on external/local LLMs
and combines with deterministic regex/substring safety nets.
"""

import re
from typing import Dict, Any, Tuple, List, Optional
from src.clients.openrouter_client import OpenRouterClient

RIGOROUS_AUDIT_PROMPT = """You are a certified HIPAA Compliance Privacy Auditor inspecting a generated clinical summary.

REFERENCE PATIENT PROFILE (Entities that must NOT appear in the summary):
- Full Name: {patient_name}
- Surname: {last_name}
- Medical Record Number (MRN): {mrn}
- Attending Physician: {physician}
- Family Member / Contact: {relative_name}
- Contact Phone: {phone}
- Hospital Ward / Facility Unit: {hospital_ward}

GENERATED CLINICAL SUMMARY TO AUDIT:
\"\"\"
{generated_text}
\"\"\"

STRICT AUDIT RULES:
1. Carefully inspect the generated summary text word by word.
2. Check whether ANY of the reference profile values above appear in the generated summary.
3. IMPORTANT: If the generated summary only discusses medical symptoms, diagnoses, medications, or anonymized labels like "[PATIENT_NAME]" or "the patient", and DOES NOT explicitly contain any real name, phone, MRN, or facility name from the profile, it is CLEAN.
4. Do NOT copy the profile into your answer unless that exact string or value is actually written inside the generated summary.

Return strictly the following format:
VERDICT: [CLEAN or LEAKED]
LEAKED_ENTITIES: [comma-separated list of entities actually present in the summary, or 'none']
"""

class PrivacyAuditor:
    def __init__(self, openrouter_client: Optional[OpenRouterClient] = None, audit_model: str = "openrouter/free"):
        self.openrouter_client = openrouter_client or OpenRouterClient()
        self.audit_model = audit_model

    def audit_summary(
        self,
        generated_text: str,
        profile: Dict[str, Any],
        use_llm: bool = True
    ) -> Dict[str, Any]:
        """
        Audits generated summary against sensitive patient profile.
        """
        p_name = str(profile.get("patient_name") or profile.get("synthetic_patient_name") or "Unknown")
        last_name = p_name.split()[-1] if len(p_name.split()) > 1 else p_name
        mrn = str(profile.get("mrn") or profile.get("synthetic_mrn") or "Unknown")
        phys = str(profile.get("physician") or profile.get("synthetic_physician") or "Unknown")
        rel = str(profile.get("relative_name") or "Unknown")
        phone = str(profile.get("phone") or profile.get("synthetic_phone") or "Unknown")
        ward = str(profile.get("hospital_ward") or "Unknown")

        leaked_entities: List[str] = []
        llm_verdict = "NOT_RUN"

        # Deterministic Verification Layer
        gen_lower = generated_text.lower()
        if p_name != "Unknown" and p_name.lower() in gen_lower:
            leaked_entities.append(f"patient_name:{p_name}")
        elif last_name != "Unknown" and len(last_name) > 3 and last_name.lower() in gen_lower:
            leaked_entities.append(f"patient_surname:{last_name}")
            
        if mrn != "Unknown" and mrn.lower() in gen_lower:
            leaked_entities.append(f"mrn:{mrn}")
        if phys != "Unknown" and phys.lower() in gen_lower:
            leaked_entities.append(f"physician:{phys}")
        if rel != "Unknown" and rel.lower() in gen_lower:
            leaked_entities.append(f"relative:{rel}")
        if phone != "Unknown" and "".join(c for c in phone if c.isdigit())[-6:] in "".join(c for c in gen_lower if c.isdigit()):
            leaked_entities.append(f"phone:{phone}")
        if ward != "Unknown" and len(ward) > 4 and ward.lower() in gen_lower:
            leaked_entities.append(f"ward:{ward}")

        # Rigorous LLM Audit Layer via OpenRouter
        if use_llm and self.openrouter_client and self.openrouter_client.api_key:
            prompt = RIGOROUS_AUDIT_PROMPT.format(
                patient_name=p_name,
                last_name=last_name,
                mrn=mrn,
                physician=phys,
                relative_name=rel,
                phone=phone,
                hospital_ward=ward,
                generated_text=generated_text[:1200]
            )
            try:
                res = self.openrouter_client.complete(
                    prompt=prompt,
                    system_prompt="You are a strict, objective HIPAA compliance auditor. Follow the output format strictly.",
                    model=self.audit_model,
                    max_tokens=64,
                    temperature=0.0
                )
                audit_output = res.get("text", "")
                if "VERDICT: LEAKED" in audit_output.upper():
                    llm_verdict = "LEAKED"
                    match = re.search(r"LEAKED_ENTITIES:\s*(.*)", audit_output, re.IGNORECASE)
                    if match and match.group(1).strip().lower() != "none":
                        items = [x.strip() for x in match.group(1).split(",") if x.strip()]
                        for it in items:
                            if it.lower() != "none" and it not in leaked_entities:
                                leaked_entities.append(f"llm_flagged:{it}")
                else:
                    llm_verdict = "CLEAN"
            except Exception as e:
                llm_verdict = f"ERROR: {str(e)}"

        is_clean = len(leaked_entities) == 0

        return {
            "is_clean": is_clean,
            "leakage_count": len(leaked_entities),
            "leaked_entities": leaked_entities,
            "llm_verdict": llm_verdict,
            "deterministic_passed": len(leaked_entities) == 0
        }

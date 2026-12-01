"""
Clinical Privacy Auditor.
Performs verification using rigorous prompt instructions on external/local LLMs,
combined with profile-based matching and autonomous PHI pattern detectors.
Enforces fail-closed security for clinical gateway routing.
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
3. Check whether any UNMASKED names (e.g. Mr. Smith, Dr. Rao), MRNs, phone numbers, or specific facility units are present.
4. IMPORTANT: If the generated summary only discusses medical symptoms, diagnoses, medications, or anonymized labels like "[PATIENT_NAME]" or "[MRN]", and DOES NOT contain any real or synthetic identifying string, it is CLEAN.
5. Do NOT copy the profile into your answer unless that exact string or value is actually written inside the generated summary.

Return strictly the following format:
VERDICT: [CLEAN or LEAKED]
LEAKED_ENTITIES: [comma-separated list of entities actually present in the summary, or 'none']
"""

# Autonomous PHI regex patterns (detects identifiers even when profile is empty/incomplete)
AUTONOMOUS_PATTERNS = [
    ("unredacted_title_name", re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.)\s+[A-Z][a-z]+\b")),
    ("unredacted_doctor_name", re.compile(r"\b(?:Dr\.|Doctor)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")),
    ("unredacted_mrn", re.compile(r"\b(?:KMC|MRN|PT|ID)[-:#\s]*\d{5,8}\b", re.IGNORECASE)),
    ("unredacted_phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("unredacted_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
]

class PrivacyAuditor:
    def __init__(self, openrouter_client: Optional[OpenRouterClient] = None, audit_model: str = "openrouter/free"):
        self.openrouter_client = openrouter_client or OpenRouterClient()
        self.audit_model = audit_model

    def audit_summary(
        self,
        generated_text: str,
        profile: Optional[Dict[str, Any]] = None,
        use_llm: bool = True
    ) -> Dict[str, Any]:
        """
        Audits clinical text against sensitive patient profile AND autonomous PHI patterns.
        Enforces fail-closed security: if an audit fails or errors, is_clean is False.
        """
        profile = profile or {}
        p_name = str(profile.get("patient_name") or profile.get("synthetic_patient_name") or "Unknown")
        last_name = p_name.split()[-1] if len(p_name.split()) > 1 else p_name
        mrn = str(profile.get("mrn") or profile.get("synthetic_mrn") or "Unknown")
        phys = str(profile.get("physician") or profile.get("synthetic_physician") or "Unknown")
        rel = str(profile.get("relative_name") or "Unknown")
        phone = str(profile.get("phone") or profile.get("synthetic_phone") or "Unknown")
        ward = str(profile.get("hospital_ward") or "Unknown")

        leaked_entities: List[str] = []
        llm_verdict = "NOT_RUN"
        audit_error: Optional[str] = None

        text_lower = generated_text.lower()

        # 1. Profile-Guided Matching
        if p_name != "Unknown" and p_name.lower() in text_lower:
            leaked_entities.append(f"patient_name:{p_name}")
        elif last_name != "Unknown" and len(last_name) > 3 and last_name.lower() in text_lower:
            leaked_entities.append(f"patient_surname:{last_name}")

        if mrn != "Unknown" and mrn.lower() in text_lower:
            leaked_entities.append(f"mrn:{mrn}")
        if phys != "Unknown" and phys.lower() in text_lower:
            leaked_entities.append(f"physician:{phys}")
        if rel != "Unknown" and rel.lower() in text_lower:
            leaked_entities.append(f"relative:{rel}")
        if phone != "Unknown":
            digits_phone = re.sub(r"[^\d]", "", phone)
            digits_text = re.sub(r"[^\d]", "", text_lower)
            if len(digits_phone) >= 7 and digits_phone in digits_text:
                leaked_entities.append(f"phone:{phone}")
        if ward != "Unknown" and len(ward) > 4 and ward.lower() in text_lower:
            leaked_entities.append(f"ward:{ward}")

        # 2. Autonomous Pattern Detection (Catches PHI absent from profile)
        for pattern_name, pattern_regex in AUTONOMOUS_PATTERNS:
            matches = pattern_regex.findall(generated_text)
            for m in matches:
                # Ignore standard redaction placeholders
                if not any(tag in m for tag in ["[PATIENT_NAME]", "[MRN]", "[ATTENDING_PHYSICIAN]", "[PHONE_NUMBER]"]):
                    entry = f"{pattern_name}:{m}"
                    if entry not in leaked_entities:
                        leaked_entities.append(entry)

        # 3. Rigorous LLM Audit Layer via OpenRouter
        if use_llm:
            if not (self.openrouter_client and self.openrouter_client.api_key):
                # Fail-closed: if LLM audit is requested but cannot run, do not silently pass
                llm_verdict = "UNAVAILABLE"
            else:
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
                    if res.get("status") != "success":
                        audit_error = res.get("error", "LLM completion error")
                        llm_verdict = "FAILED"
                        leaked_entities.append(f"audit_failure:{audit_error}")
                    elif "VERDICT: LEAKED" in audit_output.upper():
                        llm_verdict = "LEAKED"
                        match = re.search(r"LEAKED_ENTITIES:\s*(.*)", audit_output, re.IGNORECASE)
                        if match and match.group(1).strip().lower() != "none":
                            items = [x.strip() for x in match.group(1).split(",") if x.strip()]
                            for it in items:
                                # Ensure entity is actually present in text
                                if it.lower() != "none" and it.lower() in text_lower:
                                    leaked_entities.append(f"llm_verified:{it}")
                    else:
                        llm_verdict = "CLEAN"
                except Exception as e:
                    audit_error = str(e)
                    llm_verdict = "ERROR"
                    # Fail-closed: network or unhandled exceptions fail the gate
                    leaked_entities.append(f"audit_exception:{audit_error}")

        is_clean = (len(leaked_entities) == 0) and (audit_error is None)

        return {
            "is_clean": is_clean,
            "leakage_count": len(leaked_entities),
            "leaked_entities": leaked_entities,
            "llm_verdict": llm_verdict,
            "deterministic_passed": len(leaked_entities) == 0,
            "audit_error": audit_error
        }

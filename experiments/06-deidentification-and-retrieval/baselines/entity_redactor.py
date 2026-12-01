"""
HIPAA Entity Redactor with profile dictionary and pattern replacement.
"""

import re
from typing import Dict, Any

def redact_sensitive_entities(text: str, profile: Dict[str, Any]) -> str:
    """
    Replaces patient identifiers, physician names, phone numbers,
    MRNs, and facility details with standard redaction tags.
    """
    if not text:
        return ""

    redacted = text

    # Direct profile dictionary replacement
    replacements = [
        ("patient_name", "[PATIENT_NAME]"),
        ("synthetic_patient_name", "[PATIENT_NAME]"),
        ("last_name", "[PATIENT_NAME]"),
        ("mrn", "[MRN]"),
        ("synthetic_mrn", "[MRN]"),
        ("physician", "[ATTENDING_PHYSICIAN]"),
        ("synthetic_physician", "[ATTENDING_PHYSICIAN]"),
        ("relative_name", "[FAMILY_CONTACT]"),
        ("phone", "[PHONE_NUMBER]"),
        ("synthetic_phone", "[PHONE_NUMBER]"),
        ("hospital_ward", "[HOSPITAL_FACILITY_UNIT]"),
    ]

    # Also extract last name if not explicitly provided
    p_name = profile.get("patient_name") or profile.get("synthetic_patient_name")
    if p_name and isinstance(p_name, str):
        parts = p_name.strip().split()
        if len(parts) > 1 and len(parts[-1]) > 2:
            surname = parts[-1]
            pattern = re.compile(rf"\b{re.escape(surname)}\b", re.IGNORECASE)
            redacted = pattern.sub("[PATIENT_NAME]", redacted)

    for key, tag in replacements:
        val = profile.get(key)
        if val and isinstance(val, str) and len(val.strip()) > 1:
            pattern = re.compile(re.escape(val.strip()), re.IGNORECASE)
            redacted = pattern.sub(tag, redacted)

    # General Regex Redaction
    redacted = re.sub(r"\bKMC-\d{5,7}\b", "[MRN]", redacted)
    redacted = re.sub(r"\bMRN\s*:\s*\S+", "MRN: [MRN]", redacted, flags=re.IGNORECASE)
    redacted = re.sub(r"\+?\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", "[PHONE_NUMBER]", redacted)

    return redacted

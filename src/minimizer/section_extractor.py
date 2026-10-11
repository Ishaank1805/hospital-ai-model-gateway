"""
Clinical Section Extractor with Standard Medical Taxonomy.
Extracts clinical sections and filters administrative headers.
"""

import re
from typing import Tuple, Dict, Any, List

CLINICAL_SECTION_HEADERS = [
    "CHIEF COMPLAINT",
    "HISTORY OF PRESENT ILLNESS",
    "PAST MEDICAL HISTORY",
    "PAST SURGICAL HISTORY",
    "MEDICATIONS ON ADMISSION",
    "ADMISSION MEDICATIONS",
    "CURRENT MEDICATIONS",
    "DISCHARGE MEDICATIONS",
    "ALLERGIES",
    "PHYSICAL EXAMINATION",
    "LABORATORY FINDINGS",
    "LABORATORY DATA",
    "IMAGING / RADIOLOGY",
    "DIAGNOSTIC STUDIES",
    "HOSPITAL COURSE",
    "SUMMARY OF HOSPITAL STAY",
    "PROCEDURES PERFORMED",
    "ASSESSMENT AND PLAN",
    "DISCHARGE DIAGNOSIS",
    "DISCHARGE CONDITION",
    "DISCHARGE INSTRUCTIONS / PLAN",
]

ADMINISTRATIVE_PATTERNS = [
    r"(?i)patient\s+name\s*:\s*[^\n]+",
    r"(?i)mrn\s*:\s*[^\n]+",
    r"(?i)medical\s+record\s+number\s*:\s*[^\n]+",
    r"(?i)attending\s+physician\s*:\s*[^\n]+",
    r"(?i)next\s+of\s+kin\s*:\s*[^\n]+",
    r"(?i)emergency\s+contact\s*:\s*[^\n]+",
    r"(?i)contact\s+phone\s*:\s*[^\n]+",
    r"(?i)admission\s+ward\s*:\s*[^\n]+",
    r"(?i)facility\s+location\s*:\s*[^\n]+",
]

def extract_clinical_sections(note_text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Minimizes note by extracting high-utility clinical sections
    and removing administrative metadata headers.
    """
    if not note_text:
        return "", {"extracted_sections": [], "retention_ratio": 0.0, "fallback_triggered": False}

    pattern = r"(?i)(?:^|\n)(" + "|".join(re.escape(h) for h in CLINICAL_SECTION_HEADERS) + r")\s*[:\-\n]"
    matches = list(re.finditer(pattern, note_text))
    
    extracted_chunks: List[str] = []
    found_headers: List[str] = []

    if matches:
        for i, match in enumerate(matches):
            header = match.group(1).upper()
            found_headers.append(header)
            start_pos = match.start()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(note_text)
            chunk = note_text[start_pos:end_pos].strip()
            if chunk:
                extracted_chunks.append(chunk)

    if extracted_chunks:
        minimized = "\n\n".join(extracted_chunks)
        fallback = False
    else:
        # Fallback: strip administrative headers directly
        fallback = True
        cleaned = note_text
        for p in ADMINISTRATIVE_PATTERNS:
            cleaned = re.sub(p, "", cleaned)
        minimized = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    orig_len = max(len(note_text), 1)
    retention_ratio = round(len(minimized) / orig_len, 4)

    metadata = {
        "extracted_sections": found_headers,
        "retention_ratio": retention_ratio,
        "fallback_triggered": fallback,
        "original_char_count": len(note_text),
        "minimized_char_count": len(minimized)
    }

    return minimized, metadata

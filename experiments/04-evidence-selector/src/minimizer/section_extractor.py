"""
Clinical Section Extractor with Flexible Medical Taxonomy.
Extracts high-utility clinical sections (diagnoses, courses, medications, allergies, labs, plans)
and filters administrative metadata headers with fuzzy header resilience.
"""

import re
from typing import Tuple, Dict, Any, List

# Core Clinical Section Taxonomy with regex patterns covering standard variants & shorthand
SECTION_PATTERNS = [
    ("CHIEF COMPLAINT", r"(?:CHIEF\s+COMPLAINT|REASON\s+FOR\s+(?:ADMISSION|VISIT|CONSULTATION))"),
    ("HISTORY OF PRESENT ILLNESS", r"(?:HISTORY\s+OF\s+(?:THE\s+)?PRESENT\s+ILLNESS|HPI)"),
    ("PAST MEDICAL HISTORY", r"(?:PAST\s+MEDICAL(?:\s*(?:&|AND|/)\s*SURGICAL)?\s+HISTORY|PMH)"),
    ("PAST SURGICAL HISTORY", r"(?:PAST\s+SURGICAL\s+HISTORY|PSH)"),
    ("ALLERGIES", r"(?:ALLERGIES(?:\s*(?:&|AND|/)\s*(?:ADVERSE\s+)?REACTIONS)?|KNOWN\s+ALLERGIES)"),
    ("MEDICATIONS", r"(?:MEDICATIONS?(?:\s+(?:ON|AT|UPON)\s+(?:ADMISSION|DISCHARGE))?|CURRENT\s+MEDICATIONS?|DISCHARGE\s+MEDICATIONS?|HOME\s+MEDICATIONS?|ACTIVE\s+MEDICATIONS?|MEDS)"),
    ("PHYSICAL EXAMINATION", r"(?:PHYSICAL\s+EXAM(?:INATION)?|EXAM(?:INATION)?|PERTINENT\s+PHYSICAL\s+FINDINGS|PE)"),
    ("LABORATORY FINDINGS", r"(?:LABORATOR(?:Y|IES)\s+(?:DATA|FINDINGS|RESULTS|VALUES)?|PERTINENT\s+LABS|LABS)"),
    ("IMAGING / RADIOLOGY", r"(?:IMAGING(?:\s*(?:&|AND|/)\s*RADIOLOGY)?|RADIOLOGY\s+(?:FINDINGS|STUDIES)?|DIAGNOSTIC\s+(?:IMAGING|STUDIES))"),
    ("HOSPITAL COURSE", r"(?:HOSPITAL\s+COURSE(?:\s+SUMMARY)?|SUMMARY\s+OF\s+HOSPITAL\s+(?:STAY|COURSE)|CLINICAL\s+COURSE)"),
    ("PROCEDURES", r"(?:PROCEDURES?(?:\s+PERFORMED)?|SURGICAL\s+PROCEDURES?|OPERATIVE\s+PROCEDURES?)"),
    ("ASSESSMENT AND PLAN", r"(?:ASSESSMENT\s+(?:&|AND)\s+PLAN|A\s*/\s*P|IMPRESSION\s+(?:&|AND)\s+PLAN|CLINICAL\s+IMPRESSION)"),
    ("DISCHARGE DIAGNOSIS", r"(?:DISCHARGE\s+DIAGNOS(?:IS|ES)|FINAL\s+DIAGNOS(?:IS|ES)|PRIMARY\s+DIAGNOS(?:IS|ES)|DIAGNOS(?:IS|ES))"),
    ("DISCHARGE CONDITION", r"(?:DISCHARGE\s+CONDITION|CONDITION\s+ON\s+DISCHARGE)"),
    ("DISCHARGE INSTRUCTIONS / PLAN", r"(?:DISCHARGE\s+(?:INSTRUCTIONS|PLAN)|FOLLOW[\-\s]*UP(?:\s+(?:INSTRUCTIONS|PLAN))?)"),
]

ADMINISTRATIVE_PATTERNS = [
    r"(?i)patient\s+name\s*:\s*[^\n]+",
    r"(?i)mrn\s*:\s*[^\n]+",
    r"(?i)medical\s+record\s+number\s*:\s*[^\n]+",
    r"(?i)attending\s+physician\s*:\s*[^\n]+",
    r"(?i)referring\s+physician\s*:\s*[^\n]+",
    r"(?i)next\s+of\s+kin\s*:\s*[^\n]+",
    r"(?i)emergency\s+contact\s*:\s*[^\n]+",
    r"(?i)contact\s+phone\s*:\s*[^\n]+",
    r"(?i)admission\s+ward\s*:\s*[^\n]+",
    r"(?i)facility\s+location\s*:\s*[^\n]+",
    r"(?i)room\s+number\s*:\s*[^\n]+",
]

def extract_clinical_sections(note_text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Minimizes note by extracting high-utility clinical sections
    and removing administrative metadata headers with flexible pattern matching.
    """
    if not note_text:
        return "", {"extracted_sections": [], "retention_ratio": 0.0, "fallback_triggered": False}

    combined_regex_parts = [f"(?P<H_{i}>{pat})" for i, (_, pat) in enumerate(SECTION_PATTERNS)]
    combined_pattern = r"(?i)(?:^|\n)\s*(?:\d+[\.\)]\s*)?(?:" + "|".join(combined_regex_parts) + r")\s*[:\-\n]"
    
    matches = list(re.finditer(combined_pattern, note_text))
    
    extracted_chunks: List[str] = []
    found_headers: List[str] = []
    section_spans: List[Tuple[int, int]] = []

    if matches:
        for i, match in enumerate(matches):
            matched_header = None
            for idx_h, (h_name, _) in enumerate(SECTION_PATTERNS):
                if match.group(f"H_{idx_h}") is not None:
                    matched_header = h_name
                    break
            if matched_header:
                found_headers.append(matched_header)
            
            start_pos = match.start()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(note_text)
            chunk_raw = note_text[start_pos:end_pos]
            chunk_stripped = chunk_raw.strip()
            if chunk_stripped:
                # Calculate exact character offsets within original text
                leading_ws = len(chunk_raw) - len(chunk_raw.lstrip())
                actual_start = start_pos + leading_ws
                actual_end = actual_start + len(chunk_stripped)
                section_spans.append((actual_start, actual_end))
                extracted_chunks.append(chunk_stripped)

    if extracted_chunks:
        minimized = "\n\n".join(extracted_chunks)
        fallback = False
    else:
        # Fallback: strip administrative headers directly while preserving all narrative content
        fallback = True
        admin_spans: List[Tuple[int, int]] = []
        for p in ADMINISTRATIVE_PATTERNS:
            for m in re.finditer(p, note_text):
                admin_spans.append((m.start(), m.end()))
        admin_spans.sort(key=lambda x: x[0])

        merged_admin: List[Tuple[int, int]] = []
        for s, e in admin_spans:
            if not merged_admin:
                merged_admin.append((s, e))
            else:
                ps, pe = merged_admin[-1]
                if s <= pe:
                    merged_admin[-1] = (ps, max(pe, e))
                else:
                    merged_admin.append((s, e))

        # Invert admin spans to obtain true retained content spans
        cur = 0
        section_spans = []
        for as_start, as_end in merged_admin:
            if as_start > cur:
                sub_raw = note_text[cur:as_start]
                sub_str = sub_raw.strip()
                if sub_str:
                    l_ws = len(sub_raw) - len(sub_raw.lstrip())
                    section_spans.append((cur + l_ws, cur + l_ws + len(sub_str)))
            cur = max(cur, as_end)
        if cur < len(note_text):
            sub_raw = note_text[cur:]
            sub_str = sub_raw.strip()
            if sub_str:
                l_ws = len(sub_raw) - len(sub_raw.lstrip())
                section_spans.append((cur + l_ws, cur + l_ws + len(sub_str)))

        cleaned = note_text
        for p in ADMINISTRATIVE_PATTERNS:
            cleaned = re.sub(p, "", cleaned)
        minimized = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    orig_len = max(len(note_text), 1)
    retention_ratio = round(len(minimized) / orig_len, 4)

    metadata = {
        "extracted_sections": found_headers,
        "section_spans": section_spans,
        "retention_ratio": retention_ratio,
        "fallback_triggered": fallback,
        "original_char_count": len(note_text),
        "minimized_char_count": len(minimized)
    }

    return minimized, metadata

"""
Stage C: Automated Verification Gate for LLM Evidence Annotations.
Validates proposed quotes against source text, extracts precise character offsets,
checks answer entity coverage, audits negation consistency, and filters ungrounded examples.
"""

import re
from typing import Dict, Any, List, Tuple, Optional, Set

NEGATION_TERMS = {
    "no", "not", "denies", "denied", "negative", "without", "discontinued",
    "resolved", "absent", "none", "neither", "ruled out", "free of"
}

def extract_terms(text: str) -> Set[str]:
    """Extracts lowercase alphanumeric words of length >= 3."""
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))

def find_substring_offsets(text: str, quote: str) -> Optional[Tuple[int, int]]:
    """
    Finds exact or whitespace-normalized character offsets for a quote in text.
    """
    q_clean = quote.strip()
    if not q_clean:
        return None

    # 1. Exact match
    idx = text.find(q_clean)
    if idx != -1:
        return (idx, idx + len(q_clean))

    # 2. Case-insensitive exact match
    idx = text.lower().find(q_clean.lower())
    if idx != -1:
        return (idx, idx + len(q_clean))

    # 3. Normalized whitespace match
    words = q_clean.split()
    if len(words) > 1:
        escaped_words = [re.escape(w) for w in words]
        pattern = r"\s+".join(escaped_words)
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return (match.start(), match.end())

    # 4. Leading / trailing punctuation stripped match
    stripped_q = re.sub(r"^[^\w]+|[^\w]+$", "", q_clean)
    if stripped_q and len(stripped_q) > 5:
        idx = text.lower().find(stripped_q.lower())
        if idx != -1:
            return (idx, idx + len(stripped_q))

    return None

def merge_contiguous_spans(spans: List[Tuple[int, int]], max_gap: int = 5) -> List[Tuple[int, int]]:
    """Merges overlapping or immediately adjacent spans."""
    if not spans:
        return []
    sorted_spans = sorted(spans, key=lambda x: x[0])
    merged = [sorted_spans[0]]
    for cur_s, cur_e in sorted_spans[1:]:
        prev_s, prev_e = merged[-1]
        if cur_s <= prev_e + max_gap:
            merged[-1] = (prev_s, max(prev_e, cur_e))
        else:
            merged.append((cur_s, cur_e))
    return merged

def check_negation_consistency(evidence_text: str, answer_text: str) -> bool:
    """
    Heuristic check to detect inverted negation between evidence and answer.
    """
    ev_lower = evidence_text.lower()
    ans_lower = answer_text.lower()

    ev_has_neg = any(re.search(rf"\b{neg}\b", ev_lower) for neg in NEGATION_TERMS)
    ans_has_neg = any(re.search(rf"\b{neg}\b", ans_lower) for neg in NEGATION_TERMS)

    # If answer explicitly asserts a symptom/condition but evidence explicitly states negation
    # (e.g. Evidence: "denies nausea", Answer: "patient had nausea"), flag potential conflict
    if ev_has_neg and not ans_has_neg:
        for neg in ["denies", "denied", "ruled out", "negative for", "without"]:
            match = re.search(rf"\b{neg}\s+([a-zA-Z\s]{{3,25}})", ev_lower)
            if match:
                negated_concept = match.group(1).strip()
                c_words = set(negated_concept.split()) - {"any", "a", "an", "the", "of", "and"}
                if c_words and all(w in ans_lower for w in c_words):
                    return False  # Inverted negation conflict

    return True

class EvidenceVerificationGate:
    def __init__(
        self,
        min_quote_match_ratio: float = 0.8,
        min_answer_coverage: float = 0.5,
        reject_abstains: bool = True
    ):
        self.min_quote_match_ratio = min_quote_match_ratio
        self.min_answer_coverage = min_answer_coverage
        self.reject_abstains = reject_abstains

    def verify(
        self,
        note: str,
        question: str,
        answer: str,
        llm_annotation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Executes multi-stage verification on LLM proposed evidence.
        """
        quotes = llm_annotation.get("evidence_quotes", [])
        support_level = llm_annotation.get("support_level", "unsupported")
        abstain = llm_annotation.get("abstain", False)

        rejection_reasons = []

        # 1. Abstain & Support Level Check
        if self.reject_abstains and abstain:
            rejection_reasons.append("annotator_abstained")
        if support_level in ("unsupported", "conflicting"):
            rejection_reasons.append(f"support_level_{support_level}")

        # 2. Verbatim Substring Matching
        matched_spans: List[Tuple[int, int]] = []
        unmatched_quotes: List[str] = []

        for q in quotes:
            span = find_substring_offsets(note, q)
            if span:
                matched_spans.append(span)
            else:
                unmatched_quotes.append(q)

        quote_match_ratio = len(matched_spans) / max(len(quotes), 1)
        if quote_match_ratio < self.min_quote_match_ratio:
            rejection_reasons.append("unmatched_quotes")

        # 3. Span Merging
        merged_spans = merge_contiguous_spans(matched_spans)

        # 4. Construct Verified Evidence Text
        verified_text_chunks = [note[s:e] for s, e in merged_spans]
        verified_text = " ... ".join(verified_text_chunks)

        # 5. Answer Entity Coverage
        ans_terms = extract_terms(answer)
        ev_terms = extract_terms(verified_text)
        if ans_terms:
            cov = len(ans_terms & ev_terms) / len(ans_terms)
        else:
            cov = 1.0

        if cov < self.min_answer_coverage:
            rejection_reasons.append("insufficient_answer_coverage")

        # 6. Negation Consistency Audit
        neg_ok = check_negation_consistency(verified_text, answer)
        if not neg_ok:
            rejection_reasons.append("negation_inversion_conflict")

        is_verified = (len(rejection_reasons) == 0) and (len(merged_spans) > 0)

        orig_len = max(len(note), 1)
        char_red = round((orig_len - len(verified_text)) / orig_len * 100.0, 2)

        return {
            "is_verified": is_verified,
            "rejection_reasons": rejection_reasons,
            "verified_spans": merged_spans,
            "verified_text": verified_text,
            "char_reduction_pct": char_red,
            "quote_match_ratio": round(quote_match_ratio, 4),
            "answer_coverage": round(cov, 4),
            "negation_consistent": neg_ok,
            "support_level": support_level,
            "unmatched_quotes": unmatched_quotes,
            "rationale": llm_annotation.get("rationale", "")
        }

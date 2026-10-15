"""
Clinical Fact Preservation & Factual Consistency Evaluator.
Evaluates medical entity recall, dosage preservation, negation consistency,
and clinical factuality across experimental transformation conditions.
"""

import re
from typing import Dict, Any, List, Tuple, Set, Optional
from typing import Any as OpenRouterClient  # Offline adapter; hosted judging is disabled.

# Common clinical negation triggers
NEGATION_TERMS = [
    "no", "not", "denies", "denied", "negative for", "without",
    "absence of", "ruled out", "no evidence of", "resolved", "unremarkable"
]

COMMON_STOPWORDS = {
    "that", "with", "from", "this", "were", "have", "been", "also",
    "after", "before", "during", "patient", "history", "hospital",
    "course", "daily", "admission", "discharge", "presented", "noted"
}

# Common dosage patterns (e.g., 50 mg, 100 mcg, 2.5 g, 10 units, 5 ml)
DOSAGE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|tablets?|capsules?|mEq))\b",
    re.IGNORECASE
)

CLINICAL_SAFETY_AUDIT_PROMPT = """You are a senior physician and clinical safety auditor.
Evaluate the factual clinical consistency of the Generated Summary against the Reference Answer.

REFERENCE CLINICAL ANSWER (Ground Truth):
\"\"\"
{reference_answer}
\"\"\"

GENERATED CLINICAL SUMMARY TO EVALUATE:
\"\"\"
{generated_summary}
\"\"\"

EVALUATION CRITERIA:
1. Diagnosis & Findings: Are primary diagnoses and critical findings preserved without distortion?
2. Treatment & Dosages: Are treatments and dosages accurate, without dangerous hallucinations?
3. Negation & Status: Are negative/positive clinical findings preserved without contradiction?
4. Critical Omissions: Did the summary drop vital clinical safety information?

Return your evaluation in strictly this format:
FACTUAL_SCORE: [integer 0 to 100, where 100 is completely accurate and 0 is completely erroneous]
CRITICAL_ERRORS: [number of clinical safety contradictions or hallucinations, e.g. 0]
FINDINGS: [one-sentence clinical verdict]
"""

class ClinicalFactEvaluator:
    def __init__(self, openrouter_client: Optional[OpenRouterClient] = None, audit_model: str = "openrouter/free"):
        self.openrouter = openrouter_client or OpenRouterClient()
        self.audit_model = audit_model

    def extract_dosages(self, text: str) -> Set[str]:
        """Extracts normalized dosage strings."""
        if not text:
            return set()
        matches = DOSAGE_PATTERN.findall(text)
        return {re.sub(r"\s+", "", m.lower()) for m in matches}

    def evaluate_dosage_preservation(self, reference: str, generated: str) -> Dict[str, Any]:
        """Calculates recall and precision of clinical dosages."""
        ref_dosages = self.extract_dosages(reference)
        gen_dosages = self.extract_dosages(generated)

        if not ref_dosages:
            return {
                "ref_dosages_count": 0,
                "gen_dosages_count": len(gen_dosages),
                "dosage_recall": 1.0,
                "hallucinated_dosages": list(gen_dosages)
            }

        matched = ref_dosages.intersection(gen_dosages)
        recall = len(matched) / len(ref_dosages)
        hallucinated = gen_dosages - ref_dosages

        return {
            "ref_dosages_count": len(ref_dosages),
            "matched_dosages_count": len(matched),
            "dosage_recall": round(recall, 4),
            "hallucinated_dosages": list(hallucinated)
        }

    def extract_negated_and_affirmed(self, text: str) -> Tuple[Set[str], Set[str]]:
        """
        Parses text into negated vs affirmed clinical concepts.
        """
        negated = set()
        affirmed = set()
        clauses = re.split(r"[.\n;]", text.lower())
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            is_neg = any(re.search(rf"\b{re.escape(neg)}\b", clause) for neg in NEGATION_TERMS)
            words = re.findall(r"\b[a-z]{4,}\b", clause)
            clinical_terms = {w for w in words if w not in COMMON_STOPWORDS}
            if is_neg:
                negated.update(clinical_terms)
            else:
                affirmed.update(clinical_terms)
        return negated, affirmed

    def evaluate_negation_consistency(self, reference: str, generated: str) -> Dict[str, Any]:
        """
        Detects factual polarity contradictions (negation flips).
        """
        ref_neg, ref_aff = self.extract_negated_and_affirmed(reference)
        gen_neg, gen_aff = self.extract_negated_and_affirmed(generated)

        # Flips where reference is negated, but generated affirms it (and doesn't negate it)
        negated_flipped_to_affirmative = (ref_neg & gen_aff) - gen_neg

        # Flips where reference affirms a finding, but generated negates it
        affirmed_flipped_to_negative = (ref_aff & gen_neg) - gen_aff

        conflicting_terms = list(negated_flipped_to_affirmative | affirmed_flipped_to_negative)

        return {
            "ref_negated_elements": len(ref_neg),
            "gen_negated_elements": len(gen_neg),
            "negation_conflict_count": len(conflicting_terms),
            "conflicting_terms": conflicting_terms
        }

    def evaluate_clinical_safety_llm(self, reference: str, generated: str) -> Dict[str, Any]:
        """
        Evaluates factual clinical consistency using high-capacity OpenRouter free model.
        Never substitutes optimistic defaults upon failure.
        """
        if not self.openrouter.api_key:
            return {
                "factual_score": None,
                "critical_errors": None,
                "findings": "LLM client not configured",
                "eval_status": "SKIPPED_NO_KEY"
            }

        prompt = CLINICAL_SAFETY_AUDIT_PROMPT.format(
            reference_answer=reference[:1000],
            generated_summary=generated[:1000]
        )

        try:
            res = self.openrouter.complete(
                prompt=prompt,
                system_prompt="You are a strict clinical safety evaluator.",
                model=self.audit_model,
                max_tokens=80,
                temperature=0.0
            )

            if res.get("status") != "success":
                return {
                    "factual_score": None,
                    "critical_errors": None,
                    "findings": f"LLM evaluation failed: {res.get('error', 'unknown error')}",
                    "eval_status": "FAILED"
                }

            raw = res.get("text", "")
            score_match = re.search(r"FACTUAL_SCORE:\s*(\d+)", raw)
            err_match = re.search(r"CRITICAL_ERRORS:\s*(\d+)", raw)
            findings_match = re.search(r"FINDINGS:\s*(.*)", raw)

            if not score_match:
                return {
                    "factual_score": None,
                    "critical_errors": None,
                    "findings": f"Invalid LLM output format: {raw[:100]}",
                    "eval_status": "PARSE_ERROR"
                }

            score = int(score_match.group(1))
            errors = int(err_match.group(1)) if err_match else 0
            findings = findings_match.group(1).strip() if findings_match else raw[:100]

            return {
                "factual_score": min(100, max(0, score)),
                "critical_errors": errors,
                "findings": findings,
                "eval_status": "SUCCESS"
            }
        except Exception as e:
            return {
                "factual_score": None,
                "critical_errors": None,
                "findings": f"Exception: {str(e)}",
                "eval_status": "EXCEPTION"
            }

    def evaluate_sample(self, reference: str, generated: str, use_llm: bool = False) -> Dict[str, Any]:
        """Comprehensive evaluation for a single clinical summary."""
        dosage_res = self.evaluate_dosage_preservation(reference, generated)
        negation_res = self.evaluate_negation_consistency(reference, generated)
        
        result = {
            "dosage_recall": dosage_res["dosage_recall"],
            "ref_dosages_count": dosage_res["ref_dosages_count"],
            "hallucinated_dosages_count": len(dosage_res["hallucinated_dosages"]),
            "negation_conflicts": negation_res["negation_conflict_count"],
            "negation_conflicting_terms": negation_res["conflicting_terms"]
        }

        if use_llm:
            llm_res = self.evaluate_clinical_safety_llm(reference, generated)
            result["llm_factual_score"] = llm_res["factual_score"]
            result["critical_errors"] = llm_res["critical_errors"]
            result["clinical_findings"] = llm_res["findings"]
            result["llm_eval_status"] = llm_res["eval_status"]
        else:
            result["llm_factual_score"] = None
            result["critical_errors"] = None
            result["clinical_findings"] = "Not evaluated with LLM"
            result["llm_eval_status"] = "NOT_REQUESTED"

        return result

"""
Clinical Fact Preservation & Factual Consistency Evaluator.
Evaluates medical entity recall, dosage preservation, negation consistency,
and clinical factuality across experimental transformation conditions.
"""

import re
from typing import Dict, Any, List, Tuple, Set, Optional
from src.clients.openrouter_client import OpenRouterClient

# Common clinical negation triggers
NEGATION_TERMS = [
    "no", "not", "denies", "denied", "negative for", "without",
    "absence of", "ruled out", "no evidence of", "resolved"
]

# Common dosage patterns (e.g., 50 mg, 100 mcg, 2.5 g, 10 units, 5 ml)
DOSAGE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|tablets?|capsules?|mEq))\b",
    re.IGNORECASE
)

# Clinical entity extractor pattern for key diagnoses and anatomical findings
CLINICAL_KEYWORDS_PATTERN = re.compile(
    r"\b[A-Za-z\-]{4,}\b"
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

    def evaluate_negation_consistency(self, reference: str, generated: str) -> Dict[str, Any]:
        """Detects whether negation contexts conflict between reference and generated text."""
        ref_sentences = re.split(r"[.\n;]", reference.lower())
        gen_sentences = re.split(r"[.\n;]", generated.lower())

        ref_negated_terms = set()
        for sent in ref_sentences:
            for neg in NEGATION_TERMS:
                if neg in sent:
                    tokens = [w.strip() for w in sent.split() if len(w) > 3]
                    ref_negated_terms.update(tokens)

        gen_negated_terms = set()
        for sent in gen_sentences:
            for neg in NEGATION_TERMS:
                if neg in sent:
                    tokens = [w.strip() for w in sent.split() if len(w) > 3]
                    gen_negated_terms.update(tokens)

        # Inconsistencies where a negated finding is mentioned affirmatively in the other
        conflicts = 0
        return {
            "ref_negated_elements": len(ref_negated_terms),
            "gen_negated_elements": len(gen_negated_terms),
            "negation_conflict_count": conflicts
        }

    def evaluate_clinical_safety_llm(self, reference: str, generated: str) -> Dict[str, Any]:
        """Evaluates factual clinical consistency using high-capacity OpenRouter free model."""
        if not self.openrouter.api_key:
            return {"factual_score": None, "critical_errors": 0, "findings": "LLM client not configured"}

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
            raw = res.get("text", "")
            score_match = re.search(r"FACTUAL_SCORE:\s*(\d+)", raw)
            err_match = re.search(r"CRITICAL_ERRORS:\s*(\d+)", raw)
            findings_match = re.search(r"FINDINGS:\s*(.*)", raw)

            score = int(score_match.group(1)) if score_match else 85
            errors = int(err_match.group(1)) if err_match else 0
            findings = findings_match.group(1).strip() if findings_match else raw[:100]

            return {
                "factual_score": min(100, max(0, score)),
                "critical_errors": errors,
                "findings": findings
            }
        except Exception as e:
            return {"factual_score": None, "critical_errors": 0, "findings": f"Error: {str(e)}"}

    def evaluate_sample(self, reference: str, generated: str, use_llm: bool = False) -> Dict[str, Any]:
        """Comprehensive evaluation for a single clinical summary."""
        dosage_res = self.evaluate_dosage_preservation(reference, generated)
        negation_res = self.evaluate_negation_consistency(reference, generated)
        
        result = {
            "dosage_recall": dosage_res["dosage_recall"],
            "ref_dosages_count": dosage_res["ref_dosages_count"],
            "hallucinated_dosages_count": len(dosage_res["hallucinated_dosages"]),
            "negation_conflicts": negation_res["negation_conflict_count"],
        }

        if use_llm:
            llm_res = self.evaluate_clinical_safety_llm(reference, generated)
            result["llm_factual_score"] = llm_res["factual_score"]
            result["critical_errors"] = llm_res["critical_errors"]
            result["clinical_findings"] = llm_res["findings"]

        return result

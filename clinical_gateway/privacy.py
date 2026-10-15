"""Local privacy adapters. Profile access is explicit, never given to blind detectors."""
import re

from .contracts import PrivacyResult, Span, validate_spans


def replace_spans(text: str, spans: list[Span]) -> str:
    validate_spans(spans, len(text))
    merged = []
    for span in sorted(spans):
        if merged and span.start < merged[-1].end:
            prior = merged[-1]
            merged[-1] = Span(prior.start, max(prior.end, span.end), prior.label)
        else:
            merged.append(span)
    for span in reversed(merged):
        text = text[:span.start] + f"[{span.label}]" + text[span.end:]
    return text


class BaselinePrivacy:
    def __init__(self, profile_assisted=True):
        self.profile_assisted = profile_assisted
        self.name = "original_profile_assisted" if profile_assisted else "original_regex_only"

    def redact(self, text: str, profile=None) -> PrivacyResult:
        from baselines.entity_redactor import redact_sensitive_entities
        profile = (profile or {}) if self.profile_assisted else {}
        redacted = redact_sensitive_entities(text, profile)
        # Instrument the same substitutions with a source-position map; check final
        # output against immutable upstream code so the baseline algorithm cannot drift.
        current, positions, spans = text, list(range(len(text))), []

        def substitute(pattern, replacement, label, flags=0):
            nonlocal current, positions
            for match in reversed(list(re.finditer(pattern, current, flags))):
                value = match.group()
                if value == replacement:
                    continue
                phi_start = match.start()
                if replacement == "MRN: [MRN]":
                    prefix = re.match(r"(?i)MRN\s*:\s*", value)
                    phi_start += prefix.end()
                original = [index for index in positions[phi_start:match.end()] if index is not None]
                if original:
                    spans.append(Span(min(original), max(original) + 1, label))
                current = current[:match.start()] + replacement + current[match.end():]
                positions = positions[:match.start()] + [None] * len(replacement) + positions[match.end():]

        patient = profile.get("patient_name") or profile.get("synthetic_patient_name")
        if isinstance(patient, str) and len(patient.strip().split()) > 1 and len(patient.strip().split()[-1]) > 2:
            substitute(r"\b" + re.escape(patient.strip().split()[-1]) + r"\b", "[PATIENT_NAME]", "PATIENT_NAME", re.IGNORECASE)
        for key, tag in [("patient_name", "PATIENT_NAME"), ("synthetic_patient_name", "PATIENT_NAME"),
                         ("last_name", "PATIENT_NAME"), ("mrn", "MRN"), ("synthetic_mrn", "MRN"),
                         ("physician", "ATTENDING_PHYSICIAN"), ("synthetic_physician", "ATTENDING_PHYSICIAN"),
                         ("relative_name", "FAMILY_CONTACT"), ("phone", "PHONE_NUMBER"),
                         ("synthetic_phone", "PHONE_NUMBER"), ("hospital_ward", "HOSPITAL_FACILITY_UNIT")]:
            value = profile.get(key)
            if isinstance(value, str) and len(value.strip()) > 1:
                substitute(re.escape(value.strip()), f"[{tag}]", tag, re.IGNORECASE)
        substitute(r"\bKMC-\d{5,7}\b", "[MRN]", "MRN")
        substitute(r"\bMRN\s*:\s*\S+", "MRN: [MRN]", "MRN", re.IGNORECASE)
        substitute(r"\+?\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", "[PHONE_NUMBER]", "PHONE_NUMBER")
        if current != redacted:
            raise RuntimeError("Instrumented redactor diverged from pinned baseline")
        spans = sorted(set(spans))
        return PrivacyResult(redacted, spans, self.name, {"profile_assisted": self.profile_assisted})


class PresidioPrivacy:
    def __init__(self, clinical=False, model="en_core_web_sm", threshold=0.5):
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, EntityRecognizer, RecognizerResult
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine
        engine = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy", "models": [
            {"lang_code": "en", "model_name": model}]}).create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])
        self.anonymizer = AnonymizerEngine()
        self.name = "presidio_clinical" if clinical else "presidio_stock"
        self.threshold = threshold
        self.model = model
        self.clinical = clinical
        if clinical:
            self.analyzer.registry.add_recognizer(PatternRecognizer(
                supported_entity="MRN", patterns=[
                    Pattern("hospital_mrn", r"\bKMC-\d{5,7}\b", 0.95),
                    Pattern("labeled_mrn", r"(?i)(?<=MRN: )[A-Z0-9][A-Z0-9-]{3,}\b", 0.95)],
                context=["mrn", "medical record"]))
            class ClinicalNameRecognizer(EntityRecognizer):
                def __init__(self):
                    super().__init__(supported_entities=["PERSON"], name="ClinicalNameRecognizer")

                def analyze(self, text, entities, nlp_artifacts=None):
                    pattern = r"(?:\bPatient(?: Name)?\s*:\s*(?:(?:Mr|Mrs|Ms)\.\s*)?|\b(?:Dr|Mr|Mrs|Ms)\.\s+)([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){1,3})"
                    return [RecognizerResult("PERSON", m.start(1), m.end(1), 0.85)
                            for m in re.finditer(pattern, text)]
            self.analyzer.registry.add_recognizer(ClinicalNameRecognizer())

    def redact(self, text: str, profile=None) -> PrivacyResult:
        if not text:
            return PrivacyResult("", [], self.name)
        results = self.analyzer.analyze(text=text, language="en", score_threshold=self.threshold)
        if self.clinical:
            # Relative intervals/dose frequencies and numeric vital signs are clinical facts.
            def clinical_fact(result):
                value = text[result.start:result.end].strip()
                relative = r"(?i)(?:daily|nightly|weekly|monthly|today|yesterday|tomorrow|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|a|an)\s+(?:hours?|days?|weeks?|months?|years?)(?:\s+(?:ago|later|prior))?)"
                vital = r"(?i)(?:BP\s*)?\d{2,3}/\d{2,3}(?:\s*mmHg)?"
                return (result.entity_type == "DATE_TIME" and re.fullmatch(relative, value)) or (
                    result.entity_type == "ORGANIZATION" and re.fullmatch(vital, value))
            results = [result for result in results if not clinical_fact(result)]
        output = self.anonymizer.anonymize(text=text, analyzer_results=results)
        spans = [Span(r.start, r.end, r.entity_type) for r in results]
        return PrivacyResult(output.text, spans, self.name, {"profile_assisted": False, "model": self.model})


class PyDeidPrivacy:
    name = "pydeid"

    def __init__(self):
        from pyDeid import deid_string
        self.deid_string = deid_string

    def redact(self, text: str, profile=None) -> PrivacyResult:
        if not text:
            return PrivacyResult("", [], self.name)
        found, _ = self.deid_string(text)
        spans = [Span(int(item["phi_start"]), int(item["phi_end"]), "PHI") for item in found]
        return PrivacyResult(replace_spans(text, spans), spans, self.name, {"profile_assisted": False})


def make_privacy(name: str, **kwargs):
    if name == "laya":
        from .laya_privacy import LayaPrivacy
        return LayaPrivacy(**kwargs)
    factories = {"original_profile_assisted": BaselinePrivacy,
                 "original_regex_only": lambda: BaselinePrivacy(False),
                 "presidio_stock": PresidioPrivacy,
                 "presidio_clinical": lambda: PresidioPrivacy(True),
                 "pydeid": PyDeidPrivacy}
    if name not in factories:
        raise ValueError(f"Unknown privacy method: {name}")
    return factories[name]()

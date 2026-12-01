import pytest

from clinical_gateway.contracts import Span
from clinical_gateway.privacy import BaselinePrivacy, PresidioPrivacy, PyDeidPrivacy, replace_spans
from clinical_gateway.benchmark_privacy import profile_annotations, evaluate_record


def test_overlapping_redactions_preserve_dose_and_source_offsets():
    text = "Alice Jones takes 0.5 mg daily."
    result = replace_spans(text, [Span(0, 11, "PERSON"), Span(6, 11, "PERSON")])
    assert result == "[PERSON] takes 0.5 mg daily."


def test_profile_assisted_baseline_removes_repeated_names():
    text = "Amit Verma denies fever. Verma takes 0.5 mg."
    result = BaselinePrivacy().redact(text, {"patient_name": "Amit Verma"})
    assert "Verma" not in result.text
    assert "denies fever" in result.text
    assert "0.5 mg" in result.text
    assert all("Verma" in text[s.start:s.end] for s in result.spans)


def test_existing_placeholder_is_not_reported_as_new_phi():
    result = BaselinePrivacy().redact("Already [PATIENT_NAME] takes warfarin.")
    assert result.spans == []


def test_original_baseline_tracks_mrn_across_normalized_whitespace():
    result = BaselinePrivacy().redact("MRN:\tKMC-123456")
    assert "KMC-123456" not in result.text
    assert Span(5, 15, "MRN") in result.spans


def test_silver_annotations_do_not_claim_exhaustive_precision():
    record = {"patient_id": 1, "llm_injected_note": "Amit Verma takes 0.5 mg.",
              "synthetic_profile": {"patient_name": "Amit Verma"}}
    spans = profile_annotations(record)
    assert spans == [Span(0, 10, "PERSON")]
    metrics = evaluate_record(record, BaselinePrivacy())
    assert metrics["annotation_quality"] == "silver_profile_matches"
    assert metrics["precision"] is None
    assert metrics["known_identifier_residual_rate"] == 0


def test_surname_only_redaction_counts_as_partial_identifier_leakage():
    record = {"patient_id": 1, "llm_injected_note": "Amit Verma takes 0.5 mg.",
              "synthetic_profile": {"patient_name": "Amit Verma"}}
    metrics = evaluate_record(record, BaselinePrivacy())
    assert metrics["partially_unredacted_identifier_rate"] == 1


@pytest.mark.integration
def test_clinical_presidio_preserves_relative_time_and_vital_signs():
    result = PresidioPrivacy(clinical=True).redact("BP 120/80 mmHg. Review in 7 days. Takes 0.5 mg daily.")
    assert "120/80 mmHg" in result.text
    assert "7 days" in result.text
    assert "0.5 mg daily" in result.text


@pytest.mark.integration
def test_clinical_presidio_detects_mrn_and_preserves_dose_without_profile():
    result = PresidioPrivacy(clinical=True).redact("MRN: KMC-123456. Takes 0.5 mg warfarin. No fever.")
    assert "KMC-123456" not in result.text
    assert "0.5 mg warfarin" in result.text
    assert "No fever" in result.text
    assert any(s.label == "MRN" for s in result.spans)


@pytest.mark.integration
def test_pydeid_produces_original_offsets():
    text = "Patient John Smith. Email john.smith@example.com. Takes 0.5 mg."
    result = PyDeidPrivacy().redact(text)
    assert "john.smith@example.com" not in result.text
    assert "0.5 mg" in result.text
    assert all(0 <= s.start < s.end <= len(text) for s in result.spans)

import pytest

from clinical_gateway.pipeline import ClinicalPipeline
from clinical_gateway.privacy import BaselinePrivacy
from clinical_gateway.selection import LexicalSelector
from clinical_gateway.benchmark_qa import utility_metrics, cost_estimate, section_context


def test_pipeline_sanitizes_question_and_note_before_selection():
    pipe = ClinicalPipeline(BaselinePrivacy(), LexicalSelector(lambda text: len(text.split())))
    result = pipe.process("Amit Verma takes warfarin. No fever.", "What does Amit Verma take?", "Question Answering",
                          20, {"patient_name": "Amit Verma"})
    assert "Verma" not in result["sanitized_question"]
    assert "Verma" not in result["context"]
    assert result["preprocessing_ms"] >= 0


def test_empty_selection_abstains_without_restoring_full_note():
    pipe = ClinicalPipeline(BaselinePrivacy(), LexicalSelector(lambda text: len(text.split())))
    result = pipe.process("No fever.", "Which antibiotic?", "Question Answering", 20)
    assert result["status"] == "abstain_empty_selection"
    assert result["context"] == ""


def test_cost_counts_input_output_and_preprocessing():
    result = cost_estimate(100, 20, 2, 6, 0.5, 0.1)
    assert result["model_usd"] == pytest.approx(0.00032)
    assert result["preprocessing_usd"] == pytest.approx(0.05)
    assert result["total_usd"] == pytest.approx(0.05032)
    with pytest.raises(ValueError):
        cost_estimate(-1, 0, 0, 0, 0, 0)


def test_answer_overlap_penalizes_missing_clinical_information():
    assert utility_metrics("warfarin", "warfarin 0.5 mg")["token_f1"] == pytest.approx(0.4)
    assert utility_metrics("", "warfarin")["token_f1"] == 0


def test_section_baseline_passes_only_text_to_qa():
    note = "Patient Name: Amit Verma\nHospital Course:\nNo fever. Takes warfarin."
    result = section_context(note)
    assert isinstance(result, str)
    assert "No fever" in result
    assert "Amit Verma" not in result

import pytest

from clinical_gateway.benchmark_privacy import paired_summary
from clinical_gateway.benchmark_qa import consumed_token_usage
from clinical_gateway.reporting import file_hashes
from clinical_gateway.selection import FullSelector


def test_privacy_comparison_uses_same_successful_patients():
    rows = [{"patient_id": 1, "method": "a", "recall": 0.2},
            {"patient_id": 2, "method": "a", "recall": 1},
            {"patient_id": 1, "method": "b", "recall": 0.5}]
    result = paired_summary(rows, ["a", "b"])
    assert result["patient_ids"] == [1]
    assert result["methods"]["a"]["recall"] == 0.2
    assert result["methods"]["b"]["recall"] == 0.5


def test_abstention_does_not_charge_unconsumed_prompt_tokens():
    assert consumed_token_usage(100, 0, False) == {"input_tokens": 0, "output_tokens": 0, "prompt_tokens": 100}


def test_provenance_hash_changes_when_actual_tokenizer_changes(tmp_path):
    file = tmp_path / "tokenizer.json"
    file.write_text('first')
    before = file_hashes(tmp_path)
    file.write_text('second')
    assert file_hashes(tmp_path) != before


def test_full_note_rejects_invalid_budget():
    with pytest.raises(ValueError):
        FullSelector(len).select("note", "q", "task", 0)

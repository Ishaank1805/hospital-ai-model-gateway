import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("grounding_audit", Path(__file__).resolve().parents[1]/"scripts/kg_grounding_audit.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_audit_separates_dictionary_assistance_and_missing_aliases():
    text = "No asthma or xyz."
    document = {"doc_id": "d", "text": text,
                "metadata": {"audit_sentence": {"start": 0, "end": len(text)}},
                "mentions": [{"start": 3, "end": 9, "sources": ["dictionary"],
                              "candidate_cuis": [{"cui": "C1"}]}],
                "sentences": [{"start": 0, "end": len(text), "whole_sentence_cuis": [{"cui": "C1"}]}]}
    targets = [{"doc_id": "d", "targets": [{"text": "asthma", "start": 3, "end": 9},
                                             {"text": "xyz", "start": 13, "end": 16}]}]
    counts = module.audit([document], targets, {"asthma": {"C1"}})["counts"]
    assert counts["targets"] == 2 and counts["vocabulary_covered_targets"] == 1
    assert counts["union_exact"] == 1 and counts["ner_exact"] == 0
    assert counts["union_at1"] == 1 and counts["ner_at1"] == 0
    assert counts["whole_sentence_at20"] == 1


def test_audit_rejects_duplicate_documents():
    with pytest.raises(ValueError, match="duplicate"):
        module.audit([{"doc_id": "d"}, {"doc_id": "d"}], [], {})

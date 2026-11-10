import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kg_selector.selection import category_indices, graph_weights, lexical_scores, select_spans


def test_original_spans_keep_negation_units_and_source_order():
    note = "No pneumonia.\nMetformin 500 mg stopped.\nLeft leg pain."
    texts = note.splitlines()
    spans = []
    start = 0
    for t in texts:
        spans.append((start, start + len(t)))
        start += len(t) + 1
    out = select_spans(note, spans, [.9, .95, .1], len, fraction=.8)
    assert out["context"] == "No pneumonia.\nMetformin 500 mg stopped."
    assert all(note[s:e] in out["context"] for s, e in out["spans"])


def test_whole_sentence_overflow_is_explicit():
    out = select_spans("long sentence", [(0, 13)], [1.], len, fraction=.1)
    assert out["context"] == "long sentence" and out["over_budget"]


def test_explicit_broad_category_is_not_cut_to_fit_budget():
    note = "Aspirin 81 mg.\nMetformin stopped.\nOther history."
    out = select_spans(note, [(0,14),(15,33),(34,len(note))], [.5,.4,.9], len,
                       fraction=.1, required=[0,1])
    assert out["context"] == note[:33] and out["over_budget"]


def test_broad_category_does_not_fill_budget_with_unrequested_records():
    note = "Aspirin 81 mg.\nUnrelated medical history and laboratory records."
    out = select_spans(note, [(0,14), (15,len(note))], [.4,.99], len,
                       fraction=.9, required=[0])
    assert out["context"] == "Aspirin 81 mg."
    assert not out["over_budget"]


def test_graph_discount_caps_fanout_and_handles_cycles():
    graph = {"a": ["b", "c", "d"], "b": ["a", "e"]}
    result = graph_weights({"a": 1}, lambda c: graph.get(c, []), max_neighbors=2)
    assert result == {"a": 1, "b": .65, "c": .65, "e": .65 ** 2}


def test_headings_and_lexical_baseline():
    note = "Medications:\nAspirin 81 mg.\nHistory:\nNo stroke."
    spans = [(13, 27), (37, len(note))]
    assert category_indices(note, spans, ["medicine"]) == [0]
    assert lexical_scores(["No stroke.", "Aspirin 81 mg."], "Was stroke ruled out?")[0] > 0


def test_parser_validates_schema_and_retains_negated_search_target():
    from kg_selector.runtime import parse_extraction
    assert parse_extraction('{"categories":"medicine","terms":null}', "q")["parse_error"]
    got = parse_extraction('{"categories":[" medicine ","medicine"],"terms":[" pneumonia ","pneumonia"]}', "q")
    assert got["categories"] == ["medicine"] and got["terms"] == ["pneumonia"]
    assert not got["parse_error"]
    assert parse_extraction('{"categories":[],"terms":[]}', "Hello")["terms"] == []


def test_bad_spans_are_rejected():
    import pytest
    with pytest.raises(ValueError):
        select_spans("text", [(0, 5)], [1.], len)


def test_pinned_cohorts_are_disjoint_and_development_is_balanced():
    spec = importlib.util.spec_from_file_location("kg_eval", ROOT / "scripts/kg_eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    from collections import Counter
    dev, test, shift = [ev.records(role) for role in ("dev", "test", "shift")]
    assert Counter(r["qtype"] for r in dev) == {"patient_fact": 20, "timeline": 20, "relation": 20, "terminology": 20}
    assert len(test) == 800 and len(shift) == 600
    ids = [{r["patient_id"] for r in rows} for rows in (dev, test, shift)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_structured_adapter_keeps_repeated_labs(tmp_path):
    from kg_selector.__main__ import project_emr
    import json
    path = tmp_path / "emr.json"
    path.write_text(json.dumps({"lab_data": [{"name": "RBS", "value": "90", "date": "2024-01-01"},
                                            {"name": "RBS", "value": "120", "date": "2024-02-01"}]}))
    got = project_emr(path)
    assert "90 [2024-01-01]" in got and "120 [2024-02-01]" in got


def test_structured_adapter_preserves_symptom_duration_and_lab_units(tmp_path):
    from kg_selector.__main__ import project_emr
    import json
    path = tmp_path / "emr.json"
    path.write_text(json.dumps({"lab_data": [{"name": "Creatinine", "value": "1.2", "unit": "mg/dL"}],
                               "prescriptions": [{"name": "Symptoms", "value": [{"sym": "left leg pain", "dur": "4 days"}]}]}))
    got = project_emr(path)
    assert "unit=mg/dL" in got and "dur=4 days" in got and "left leg pain" in got


def test_structured_adapter_keeps_numeric_zero_and_numeric_vitals(tmp_path):
    from kg_selector.__main__ import project_emr
    import json
    path = tmp_path / "emr.json"
    path.write_text(json.dumps({"lab_data": [{"name": "Glucose", "value": 0}],
                               "prescriptions": [{"name": "Pulse", "value": 72}]}))
    got = project_emr(path)
    assert "Glucose = 0" in got and "Pulse: 72" in got


def test_evaluation_plumbing_rejects_incomplete_answers(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("kg_eval_test", ROOT / "scripts/kg_eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    import json
    from types import SimpleNamespace
    rows = ev.records("dev")[:2]
    monkeypatch.setattr(ev, "records", lambda role: rows)
    monkeypatch.setattr(ev, "token_counter", lambda: lambda t: len(t.split()))
    for key in ("original", "qwen25", "qwen35"):
        ev.append(tmp_path / f"features-dev-{key}.jsonl", [
            {"patient_id": r["patient_id"], "features": {"spans": [[0, len(r["note"])]],
             "scores": [1.], "no_graph_scores": [1.], "original_kept": [0]}} for r in rows])
    ev.cmd_contexts(SimpleNamespace(run=tmp_path, role="dev"))
    contexts = ev.read(tmp_path / "contexts-dev.jsonl")
    assert len(contexts) == 18
    import pytest
    with pytest.raises(ValueError, match="incomplete"):
        ev.summary(tmp_path, "dev")
    ev.append(tmp_path / "answers-dev-0-of-1.jsonl", [
        {"patient_id": r["patient_id"], "qtype": r["qtype"], "method": r["method"],
         "metrics": {"squad_f1": .5}} for r in contexts])
    result = ev.summary(tmp_path, "dev")
    assert result["full_note"]["all"]["mean_share"] == 1
    assert result["full_note"]["all"]["delta"]["mean_diff"] == 0
    original_read = ev.read
    monkeypatch.setattr(ev, "read", lambda path: contexts[:-1] if path.name == "contexts-dev.jsonl" else original_read(path))
    with pytest.raises(ValueError, match="contexts incomplete"):
        ev.summary(tmp_path, "dev")

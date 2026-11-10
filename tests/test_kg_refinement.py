import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_selector.refinement import POLICIES, query_intent, repetition_similarity, select_refined
from kg_selector.selection import select_spans


def fixture_spans(lines):
    note = "\n".join(lines)
    spans = []
    cursor = 0
    for line in lines:
        spans.append((cursor, cursor+len(line)))
        cursor += len(line)+1
    return note, spans


def test_intent_uses_question_and_terminology_precedes_reasoning():
    assert query_intent("What does HUS stand for in this diagnosis?") == "terminology"
    assert query_intent("Why was aspirin stopped?") == "broad"
    assert query_intent("What is the primary condition?") == "broad"
    assert query_intent("What is the last creatinine value?") == "other"


def test_uniform65_is_exact_previous_selection():
    note, spans = fixture_spans(["No pneumonia.", "Metformin 500 mg stopped.", "Longer unrelated history text."])
    scores = [.9,.95,.1]
    got = select_refined(note, spans, scores, "What medication?", len, "uniform65")
    old = select_spans(note, spans, scores, len, .65)
    for key in old:
        assert got[key] == old[key]


def test_continuation_block_keeps_test_and_its_result_whole():
    note, spans = fixture_spans(["A biopsy was performed.", "It showed no malignancy.",
                                "Unrelated older history was discussed during another visit."])
    got = select_refined(note, spans, [.9,.1,.05], "What did the biopsy show?", len, "blocks70")
    assert got["context"] == "\n".join(note[s:e] for s,e in got["spans"])
    assert "A biopsy was performed." in got["context"]
    assert "It showed no malignancy." in got["context"]
    assert "Unrelated" not in got["context"]


def test_top_block_overflow_is_explicit_and_does_not_truncate():
    note, spans = fixture_spans(["A long clinical finding was recorded.", "This was confirmed by biopsy."])
    got = select_refined(note, spans, [.1,1.], "Expand ABC", len, "intent90_blocks")
    assert got["context"] == note and got["over_budget"]


def test_broad_required_spans_stay_exclusive_with_blocks():
    note, spans = fixture_spans(["Aspirin was stopped.", "This unrelated sentence is outside the requested category."])
    got = select_refined(note, spans, [.1,.99], "Show medications", len, "blocks70", required=[0])
    assert got["context"] == "Aspirin was stopped."


def test_invalid_policy_or_spans_fail():
    with pytest.raises(ValueError):
        select_refined("abc", [(0,4)], [1.], "question", len, "blocks70")
    with pytest.raises(ValueError):
        select_refined("abc", [(0,3)], [1.], "question", len, "unknown")


def test_refinement_splits_are_balanced_and_disjoint_from_previous_study():
    import json
    from collections import Counter
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import kg_refine as R
    import kg_eval as E
    development, confirmation = R.dataset("development"), R.dataset("confirmation")
    assert len(development)==400 and len(confirmation)==1920
    assert set(Counter(r["qtype"] for r in development).values())=={100}
    assert set(Counter(r["qtype"] for r in confirmation).values())=={480}
    previous=[E.records(role) for role in ("dev","test","shift")]
    prior={r["patient_id"] for rows in previous for r in rows}
    d={r["patient_id"] for r in development}; c={r["patient_id"] for r in confirmation}
    assert not (d & c or d & prior or c & prior)
    notes=[{" ".join(r["note"].split()) for r in rows} for rows in previous+[development,confirmation]]
    for i,group in enumerate(notes):
        assert all(not group & other for other in notes[i+1:])


def test_refinement_pipeline_checks_coverage_and_quality_gate(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"scripts"))
    import kg_refine as R
    rows=R.dataset("development")[:2]
    monkeypatch.setattr(R,"dataset",lambda role:rows)
    monkeypatch.setattr(R.E,"token_counter",lambda:lambda text:len(text.split()))
    R.E.append(tmp_path/"features-development.jsonl",[
        {"patient_id":r["patient_id"],"features":{"spans":[[0,len(r["note"])]],"scores":[1.],
         "no_graph_scores":[1.],"required":[]}} for r in rows])
    args=SimpleNamespace(run=tmp_path,role="development")
    R.E.write_new(tmp_path/"manifest.json",{"policies":{p:POLICIES[p] for p in R.DEFAULT_POLICIES}})
    R.cmd_contexts(args)
    contexts=R.checked_contexts(tmp_path,"development")
    assert len(contexts)==16
    with pytest.raises(ValueError,match="answers incomplete"):
        R.summarize(tmp_path,"development")
    R.E.append(tmp_path/"answers-development.jsonl",[
        {"patient_id":r["patient_id"],"method":r["method"],"qtype":r["qtype"],"metrics":{"squad_f1":.5}}
        for r in contexts])
    assert R.summarize(tmp_path,"development")["uniform65"]["all"]["mean_share"]==1.
    # Perfect QA without reduction must not qualify.
    with pytest.raises(SystemExit,match="No policy qualifies"):
        R.cmd_freeze(args)
    assert not (tmp_path/"frozen.json").exists()
    assert (tmp_path/"selection-failed.json").exists()
    with pytest.raises(FileNotFoundError):
        R.require_freeze(SimpleNamespace(run=tmp_path,role="confirmation"))


def test_refinement_freezes_only_a_qualifying_policy_and_checks_definition(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"scripts"))
    import kg_refine as R
    table={p:{"all":{"mean_share":.8,"f1":.5,"delta":{"ci_low":-.01}}} for p in R.POLICIES}
    R.E.write_new(tmp_path/"manifest.json",{"policies":POLICIES})
    table["intent85"]["all"]["mean_share"]=.65
    table["uniform70"]["all"].update({"mean_share":.5,"delta":{"ci_low":-.03}})
    monkeypatch.setattr(R,"summarize",lambda run,role:table)
    (tmp_path/"contexts-development.jsonl").write_text("fixture\n")
    R.cmd_freeze(SimpleNamespace(run=tmp_path))
    chosen=R.frozen(tmp_path)
    assert chosen["method"]=="intent85"
    chosen["policy"]={**chosen["policy"],"other":.99}
    (tmp_path/"frozen.json").write_text(json.dumps(chosen))
    with pytest.raises(ValueError,match="definition changed"):
        R.frozen(tmp_path)


def test_diversification_avoids_spending_budget_on_repeated_summary():
    note,spans=fixture_spans(["Persistent cough and fatigue were recorded.",
                             "Persistent cough and fatigue were recorded again.",
                             "Kidney function recovered after treatment."])
    result=select_refined(note,spans,[.95,.94,.90],"What happened to cough and kidney function?",len,"coverage70")
    assert "Kidney function recovered" in result["context"]
    assert "recorded again" not in result["context"]
    assert result["context"]=="\n".join(note[s:e] for s,e in result["spans"])


def test_repetition_penalty_does_not_merge_numbers_negation_or_laterality():
    assert repetition_similarity("Creatinine 1.2 mg/dL","Creatinine 2.1 mg/dL")==0
    assert repetition_similarity("No pneumonia.","Pneumonia.")==0
    assert repetition_similarity("Left leg pain.","Right leg pain.")==0
    assert repetition_similarity("Cough and fatigue.","Cough and fatigue.")==1


def test_exact_development_prompt_reuse_checks_inputs_and_records_source(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"scripts"))
    import kg_refine as R
    rows=R.dataset("development")[:1]
    monkeypatch.setattr(R,"dataset",lambda role:rows)
    monkeypatch.setattr(R.E,"token_counter",lambda:lambda text:len(text.split()))
    source,new=tmp_path/"source",tmp_path/"new"
    for run,names in [(source,R.DEFAULT_POLICIES),(new,("uniform70","coverage70"))]:
        run.mkdir()
        R.E.write_new(run/"manifest.json",{"policies":{p:POLICIES[p] for p in names},
                      "source_hashes":{"kg_selector/runtime.py":R.C.sha256_file(root/"kg_selector/runtime.py")}})
        R.E.append(run/"features-development.jsonl",[{"patient_id":rows[0]["patient_id"],"features":{
            "spans":[[0,len(rows[0]["note"])]],"scores":[1.],"no_graph_scores":[1.],"required":[]}}])
        R.cmd_contexts(SimpleNamespace(run=run,role="development"))
    old=R.checked_contexts(source,"development")
    R.E.append(source/"answers-development.jsonl",[{"patient_id":r["patient_id"],"qtype":r["qtype"],
                "method":r["method"],"answer":"cached","metrics":{"squad_f1":.5}} for r in old])
    signature={"contexts_sha256":R.C.sha256_file(source/"contexts-development.jsonl"),
               "reader":R.E.PINS["reader"],"batch_size":8,"max_new_tokens":100}
    R.E.write_new(source/"answer-inputs-development.json",signature)
    args=SimpleNamespace(run=new,role="development",source_run=source)
    R.cmd_reuse(args)
    reused=R.E.read(new/"answers-development.jsonl")
    assert len(reused)==4 and all(r["reused_from"]["run"]==str(source) for r in reused)
    assert {r["method"] for r in reused}==R.expected_methods(new,"development")
    signature["contexts_sha256"]="changed"
    (source/"answer-inputs-development.json").write_text(json.dumps(signature))
    with pytest.raises(ValueError,match="source contexts changed"):
        R.cmd_reuse(args)


def test_nomination_keeps_failed_gate_explicit_and_refuses_post_confirmation(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"scripts"))
    import kg_refine as R
    source,target=tmp_path/"source",tmp_path/"target"
    source.mkdir();target.mkdir()
    (source/"answers-development.jsonl").write_text("source predictions\n")
    R.E.write_new(source/"manifest.json",{"policies":{"uniform70":POLICIES["uniform70"]}})
    R.E.write_new(target/"manifest.json",{"policies":{"uniform70":POLICIES["uniform70"]}})
    stats={"f1":.49,"mean_share":.68,"delta":{"mean_diff":-.01,"ci_low":-.025,"ci_high":.005}}
    monkeypatch.setattr(R,"summarize",lambda run,role:{"uniform70":{"all":stats}})
    args=SimpleNamespace(run=target,role="development",source_run=source)
    R.cmd_nominate(args)
    chosen=R.frozen(target)
    assert chosen["method"]=="uniform70" and chosen["development_confidence_gate_passed"] is False
    assert "Unqualified" in chosen["status"]
    (target/"features-confirmation.jsonl").write_text("already started\n")
    with pytest.raises(ValueError,match="after confirmation"):
        R.cmd_nominate(args)

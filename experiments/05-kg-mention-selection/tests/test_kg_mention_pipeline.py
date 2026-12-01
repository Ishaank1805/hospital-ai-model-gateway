import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("mention_eval",ROOT/"scripts/kg_mention_eval.py")
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


@pytest.fixture
def study(tmp_path,monkeypatch):
    a=SimpleNamespace(run=tmp_path/"run",role="development")
    M.init(a)
    records=[{"patient_id":"1"},{"patient_id":"2"}]
    monkeypatch.setattr(M,"dataset",lambda role:records)
    contexts=[];answers=[]
    for i,r in enumerate(records):
        for method in M.methods(a):
            contexts.append({**r,"method":method,"qtype":"patient_fact","band":"development",
                             "question":"Question?","gold":"reference",
                             "context":"A. B." if method=="full_note" else "A.",
                             "note_tokens":6,"context_tokens":6 if method=="full_note" else 2})
            answers.append({**r,"method":method,"answer":"answer","metrics":{"squad_f1":.8-.2*i}})
    M.E.append(a.run/"contexts-development.jsonl",contexts)
    M.E.append(a.run/"answers-development.jsonl",answers)
    return a


def test_complete_quality_preserving_candidate_can_freeze(study):
    M.freeze(study)
    frozen=json.loads((study.run/"frozen.json").read_text())
    assert frozen["method"] in M.POLICIES
    assert frozen["development"]["n"]==2 and frozen["development"]["delta"]["ci_low"]==0
    assert frozen["sources"]==M.source_hashes()


def test_failed_quality_is_retained_and_cannot_freeze(study):
    path=study.run/"answers-development.jsonl"
    rows=M.E.read(path)
    for row in rows:
        if row["method"]!="full_note":row["metrics"]["squad_f1"]=0.
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(SystemExit,match="qualifies"):M.freeze(study)
    assert (study.run/"selection-failed.json").exists() and not (study.run/"frozen.json").exists()


def test_no_reduction_cannot_qualify_even_with_identical_answers(study):
    path=study.run/"contexts-development.jsonl";rows=M.E.read(path)
    for r in rows:r["context_tokens"]=r["note_tokens"]
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(SystemExit):M.freeze(study)


def test_missing_prediction_cannot_produce_summary(study):
    path=study.run/"answers-development.jsonl";rows=M.E.read(path)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows[:-1]))
    with pytest.raises(ValueError,match="incomplete"):M.summary(study)


def test_source_change_refuses_study_resume(study):
    path=study.run/"manifest.json";manifest=json.loads(path.read_text())
    manifest["sources"]["kg_selector/mention_selection.py"]="changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="sources"):M.guard(study)


def test_exact_development_cache_preserves_predictions_and_checks_signature(study):
    signature={"contexts_sha256":M.C.sha256_file(study.run/"contexts-development.jsonl"),
               "reader":{"gpu":"NVIDIA GeForce RTX 2080 Ti"},"batch_size":8,"max_new_tokens":100}
    M.E.write_new(study.run/"answer-inputs-development.json",signature)
    target=SimpleNamespace(run=study.run.parent/"new-run",role="development",source_run=study.run)
    M.init(target)
    (target.run/"contexts-development.jsonl").write_bytes((study.run/"contexts-development.jsonl").read_bytes())
    M.reuse(target)
    copied=M.E.read(target.run/"answers-development.jsonl")
    assert len(copied)==len(M.E.read(study.run/"answers-development.jsonl"))
    assert all(r["reused_from"]["run"]==str(study.run) for r in copied)
    assert M.summary(target)==M.summary(study)


def test_confirmation_cannot_import_development_predictions(study,monkeypatch):
    monkeypatch.setattr(M,"guard",lambda a:None)
    study.role="confirmation";study.source_run=study.run
    with pytest.raises(ValueError,match="development"):M.reuse(study)

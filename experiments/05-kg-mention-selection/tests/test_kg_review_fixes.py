from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kg_selector import runtime
from kg_selector.mention_grounding import medication_events
from kg_selector.__main__ import project_emr


def test_concept_index_rejects_unknown_pickle_before_loading_or_gpu(tmp_path,monkeypatch):
    (tmp_path/"GraphModel_SNOMED_CUI_Embedding.pkl").write_bytes(b"untrusted pickle")
    def forbidden(*args,**kwargs):raise AssertionError("resource loaded before artifact verification")
    monkeypatch.setattr(runtime.pickle,"load",forbidden)
    monkeypatch.setattr(runtime,"check_gpu",forbidden)
    with pytest.raises(ValueError,match="unrecognized concept artifact"):
        runtime.ConceptIndex(tmp_path,"unused revision")


@pytest.mark.parametrize("name,accepted",[("NVIDIA GeForce RTX 2080 Ti",True),
    ("NVIDIA GeForce GTX 1080 Ti",False),("NVIDIA GeForce RTX 3090",False),
    ("NVIDIA A100",False),("NVIDIA GeForce RTX 4090",False)])
def test_direct_python_gpu_policy(name,accepted,monkeypatch):
    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda:name))
    monkeypatch.setenv("SLURM_JOB_ID","test")
    monkeypatch.setitem(sys.modules,"torch",torch)
    if accepted:assert runtime.check_gpu() is torch
    else:
        with pytest.raises(RuntimeError,match="RTX 2080 Ti"):runtime.check_gpu()


def test_direct_python_requires_slurm_before_cuda_probe(monkeypatch):
    def forbidden():raise AssertionError("CUDA probed outside allocation")
    monkeypatch.delenv("SLURM_JOB_ID",raising=False)
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(cuda=SimpleNamespace(is_available=forbidden)))
    with pytest.raises(RuntimeError,match="SLURM"):runtime.check_gpu()


@pytest.mark.parametrize("text",["Aspirin wasn't stopped.","Aspirin isn’t stopped.","Don't stop aspirin."])
def test_contracted_negation_preserves_action_and_source_offsets(text):
    start=text.casefold().index("aspirin")
    events=medication_events(text,start,start+7,0,len(text),True)
    assert len(events)==1 and events[0]["factuality"]=="negated"
    cue=events[0]["cue"]
    assert text[cue["start"]:cue["end"]]==cue["text"]


def test_generic_start_end_stop_attributes_survive_projection(tmp_path):
    import json
    path=tmp_path/"record.json"
    path.write_text(json.dumps({"prescriptions":[
        {"name":"Symptoms","value":[{"sym":"pain","dur":"4 days","start":"2024-02-26","end":"2024-03-01"}]},
        {"medicine":"Aspirin","stop":"2024-03-02"}]}))
    text,records=project_emr(path,with_records=True)
    symptom=next(r for r in records if r["category"]=="symptom")
    medicine=next(r for r in records if r["category"]=="medicine")
    assert symptom["raw_attributes"]["end"]=="2024-03-01"
    assert symptom["raw_attributes"]["start"]=="2024-02-26"
    assert medicine["raw_attributes"]["stop"]=="2024-03-02"
    assert "end=2024-03-01" in text and "stop=2024-03-02" in text

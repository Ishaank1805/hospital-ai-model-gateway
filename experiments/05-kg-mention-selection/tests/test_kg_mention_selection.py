import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kg_selector.mention_selection import candidate_weights,features,pure_categories,select


def mention(text,cui,sentence_id=0):
    return {"text":text,"link_text":text,"sources":["scispacy_broad"],"sentence_id":sentence_id,
            "alias_cui_candidates":[cui],"candidate_cuis":[],"context_flags":{"is_negated":True}}


def example():
    note = "No pneumonia.\nAspirin stopped.\nUnrelated records."
    texts = note.splitlines();start=0;sentences=[]
    for i,text in enumerate(texts):
        sentences.append({"text":text,"start":start,"end":start+len(text),"sentence_id":i});start+=len(text)+1
    d={"text":note,"sentences":sentences,"mentions":[mention("pneumonia","C1"),mention("aspirin","C2",1)]}
    q={"text":"Was pneumonia ruled out?","mentions":[mention("pneumonia","C1")]}
    return d,q


def test_mention_features_match_concepts_and_keep_negative_source():
    d,q=example();f=features(d,q,lambda c:[])
    assert f["direct"][0]>0 and f["direct"][1]==0
    selected=select(d["text"],q["text"],f,len,"mention65")
    assert "No pneumonia." in selected["context"]
    assert d["mentions"][0]["context_flags"]["is_negated"]
    assert selected["context"]=="\n".join(d["text"][a:b] for a,b in selected["spans"])


def test_one_hop_match_is_separate_from_direct_match():
    d,q=example();q["mentions"]=[mention("dyspnea","C3")]
    f=features(d,q,lambda c:["C1"] if c=="C3" else [])
    assert f["direct"]==[0,0,0]
    assert f["graph"][0]>0 and f["graph"][1]==0
    graph=select(d["text"],q["text"],f,len,"mention65")
    absent=select(d["text"],q["text"],f,len,"mention65",use_graph=False)
    assert graph["scores"][0]>absent["scores"][0]


def test_candidates_are_retrieval_alternatives_and_generic_words_are_rejected():
    m=mention("asthma","C1");m["alias_cui_candidates"]=["C1","C2"]
    m["candidate_cuis"]=[{"cui":"C3","score":.9,"in_graph":True},{"cui":"C4","score":.6,"in_graph":True}]
    weights=candidate_weights(m)
    assert weights["C1"]==weights["C2"]==.5 and weights["C3"]>0 and "C4" not in weights
    m["link_text"]="patient";assert candidate_weights(m)=={}
    m["link_text"]="asthma";m["sources"]=["dictionary"];assert candidate_weights(m)=={}


def test_pure_broad_request_keeps_all_requested_headed_records():
    assert pure_categories("Please show all my medications and lab results")==["medicine","lab"]
    assert pure_categories("Show medications for diabetes")==[]
    note="Medications:\nAspirin stopped.\nLabs:\nCreatinine 2 mg/dL.\nHistory:\nOld fracture."
    texts=note.splitlines();pos=0;sentences=[]
    for i,text in enumerate(texts):
        sentences.append({"text":text,"start":pos,"end":pos+len(text),"sentence_id":i});pos+=len(text)+1
    d={"text":note,"sentences":sentences,"mentions":[]};q={"text":"Show all medications and labs","mentions":[]}
    f=features(d,q,lambda c:[]);out=select(note,q["text"],f,len,"adaptive95")
    assert "Aspirin stopped." in out["context"] and "Creatinine 2 mg/dL." in out["context"]
    assert "Old fracture" not in out["context"]


def test_unheaded_broad_request_returns_full_source_with_reason():
    d,q=example();q={"text":"Show all my medications","mentions":[]}
    out=select(d["text"],q["text"],features(d,q,lambda c:[]),len,"mention65")
    assert out["context"]==d["text"] and out["fallback"]=="broad_category_without_reliable_headings"


def test_lexical_ablation_is_independent_of_concept_coverage():
    d,q=example();f=features(d,q,lambda c:[])
    first=select(d["text"],q["text"],f,len,"mention65",lexical_only=True)
    f["concept_coverage"]=[[0],[0],[0]];f["query_concept_groups"]=[{"made_up":1}]
    second=select(d["text"],q["text"],f,len,"mention65",lexical_only=True)
    assert first["context"]==second["context"] and first["scores"]==second["scores"]


def test_bad_source_offsets_are_rejected():
    d,q=example();f=features(d,q,lambda c:[]);f["spans"][0]=[0,len(d["text"])+1]
    with pytest.raises(ValueError,match="span"):
        select(d["text"],q["text"],f,len,"mention65")


def test_new_confirmation_is_patient_and_note_disjoint_and_balanced():
    import json,hashlib
    rows=[json.loads(l) for l in (ROOT/"data/kg_mention_confirmation.jsonl").read_text().splitlines()]
    excluded=set((ROOT/"data/mention_excluded_patient_ids.txt").read_text().split())
    assert len(rows)==len({r["patient_id"] for r in rows})==2000
    assert not excluded & {r["patient_id"] for r in rows}
    norm=lambda t:hashlib.sha256(" ".join(t.split()).encode()).hexdigest()
    old={norm(json.loads(l)["note"]) for name in ("calibration","test","shift") for l in (ROOT/f"data/menu_{name}.jsonl").read_text().splitlines()}
    assert len({norm(r["note"]) for r in rows})==2000
    assert not old & {norm(r["note"]) for r in rows}
    from collections import Counter
    assert set(Counter((r["band"],r["qtype"]) for r in rows).values())=={250}


def test_sampler_rejects_missing_cells():
    spec=importlib.util.spec_from_file_location("mention_data",ROOT/"scripts/kg_mention_data.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with pytest.raises(ValueError,match="missing"):
        module.draw([],set(),set(),1)


def make_doc(text):
    sentences=[];pos=0
    for i,line in enumerate(text.splitlines()):
        sentences.append({"sentence_id":i,"start":pos,"end":pos+len(line),"text":line});pos+=len(line)+1
    return {"text":text,"sentences":sentences,"mentions":[]}


def test_broad_abbreviations_preserve_every_requested_identifier():
    d=make_doc("Patient Name: [REDACTED]\nMRI was normal.\nCT was avoided.\nVitamin D was stopped.")
    q={"text":"Which abbreviations are used in this note?","mentions":[]}
    f=features(d,q,lambda c:[]);out=select(d["text"],q["text"],f,len,"literal65")
    assert f["terminology_scope"]=="all_abbreviations"
    assert "MRI was normal." in out["context"] and "CT was avoided." in out["context"]
    assert "Patient Name" not in out["context"] and "Vitamin D" not in out["context"]


def test_specific_short_identifier_is_not_lost_to_generic_query_words():
    d=make_doc("CT was negative.\nAn MRI was performed.")
    q={"text":"Was CT performed?","mentions":[]}
    out=select(d["text"],q["text"],features(d,q,lambda c:[]),len,"literal65")
    assert "CT was negative." in out["context"]


def test_specific_abbreviation_keeps_definition_and_all_mentions():
    d=make_doc("Magnetic resonance imaging.\nMRI was normal.\nUnrelated history.")
    d["mentions"]=[{"text":"MRI","link_text":"MRI","sources":["scispacy_broad"],"sentence_id":1,
                    "alias_cui_candidates":[],"abbreviation_definition_span":[0,26]}]
    q={"text":"What does MRI stand for?","mentions":[]}
    f=features(d,q,lambda c:[]);out=select(d["text"],q["text"],f,len,"focus95")
    assert "Magnetic resonance imaging." in out["context"] and "MRI was normal." in out["context"]
    assert "Unrelated history" not in out["context"] and out["over_budget"]


def test_original_whitespace_is_preserved_without_bridging_omitted_text():
    from kg_selector.mention_selection import render
    text="A.  B.\n\nC.";spans=[[0,2],[4,6],[8,10]]
    kept,context=render(text,spans,{0,1},True)
    assert kept==[[0,6]] and context=="A.  B."
    kept,context=render(text,spans,{0,2},True)
    assert kept==[[0,2],[8,10]] and context=="A.\nC."


def test_requested_procedure_and_recovery_sections_have_focus_scores():
    d=make_doc("Diagnosis:\nAsthma.\nProcedures:\nBronchoscopy.\nFollow-up:\nRecovered.")
    q={"text":"What procedure was performed and how was recovery?","mentions":[]}
    f=features(d,q,lambda c:[])
    assert f["focus"][1]==0 and f["focus"][3]==1 and f["focus"][5]==1


def test_clinical_all_acronym_is_not_filtered_as_an_english_word():
    from kg_selector.mention_selection import identifiers
    assert "ALL" in identifiers("What does ALL stand for?")

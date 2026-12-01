import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kg_selector.__main__ import project_emr
from kg_selector.mention_selection import features,pure_categories,select


def document(text,records=None):
    result={"text":text,"mentions":[],"sentences":[{"text":text,"sentence_id":0,"start":0,"end":len(text)}]}
    if records is not None:result["record_sections"]=records
    return result


@pytest.mark.parametrize("phrase,category",[
    ("medications","medicine"),("lab results","lab"),("diagnoses","diagnosis"),
    ("symptoms","symptom"),("medical history","history"),("vital signs","vitals"),
    ("recommended labs","recommended_labs"),("demographics","demographics"),
    ("discharge instructions","discharge"),("comorbidities","comorbidity"),("comments","comment")])
def test_all_original_emr_categories_are_selective(phrase,category):
    categories=["medicine","lab","diagnosis","symptom","history","vitals","recommended_labs","demographics","discharge","comorbidity","comment"]
    text="";records=[]
    for name in categories:
        line=f"{name}: Evidence for {name}."
        records.append({"category":name,"start":len(text),"end":len(text)+len(line)})
        text+=line+"\n"
    q=document("Show my "+phrase);d=document(text,records)
    assert pure_categories(q["text"])==[category]
    out=select(text,q["text"],features(d,q,lambda c:[]),len,"conservative65")
    expected=next(r for r in records if r["category"]==category)
    assert out["context"]==text[expected["start"]:expected["end"]]


def test_full_record_request_is_never_arbitrarily_cut():
    text="No pneumonia. Other records."
    d=document(text);q=document("Show my full medical record")
    result=select(text,q["text"],features(d,q,lambda c:[]),len,"conservative63")
    assert result["context"]==text and result["fallback"]=="all_records_requested"


def test_projection_preserves_medication_status_and_nested_record_boundaries(tmp_path):
    p=tmp_path/"emr.json"
    p.write_text(json.dumps({"age":69,"prescriptions":[
        {"medicine":"Aspirin 81 mg","status":"discontinued","stop_date":"2024-02-01"},
        {"name":"Comments","value":"A quotation follows.\nmedicine: this is a comment, not a prescription"}],
        "discharge_summary":[{"text":"Discharge instructions:\nMedications:\nContinue other medication.\nLabs:\nCheck later."}]}))
    text,records=project_emr(p,with_records=True)
    assert text==project_emr(p)
    medication=next(r for r in records if r["category"]=="medicine")
    assert medication["raw_attributes"]["status"]=="discontinued"
    assert "status=discontinued" in text and "stop_date=2024-02-01" in text
    d=document(text,records)
    for question,category in [("Show my medications","medicine"),("Show my discharge instructions","discharge")]:
        q=document(question);result=select(text,question,features(d,q,lambda c:[]),len,"conservative65")
        record=next(r for r in records if r["category"]==category)
        assert result["context"]==text[record["start"]:record["end"]]
        assert "quotation" not in result["context"]


def test_broad_abbreviation_list_preserves_full_context():
    text="MRI was normal. The diagnosis supplied the context."
    q=document("Which abbreviations are used in this note?");d=document(text)
    out=select(text,q["text"],features(d,q,lambda c:[]),len,"conservative65")
    assert out["context"]==text and out["fallback"]=="broad_terminology_requires_full_record"


def test_specific_abbreviation_preserves_surrounding_clinical_context():
    text="MRI was normal.\nThe neurological diagnosis provides context.\nFurther investigation was planned."
    d=document(text);pos=0;d["sentences"]=[]
    for i,line in enumerate(text.splitlines()):
        d["sentences"].append({"text":line,"sentence_id":i,"start":pos,"end":pos+len(line)});pos+=len(line)+1
    q=document("What does MRI stand for?")
    out=select(text,q["text"],features(d,q,lambda c:[]),len,"conservative63")
    assert "MRI was normal." in out["context"] and out["policy"]=="conservative63"
    assert "diagnosis provides context" in out["context"]


def test_generic_treatment_request_uses_typed_record_focus():
    text="lab: RBS 90 mg/dL.\nmedicine: Aspirin 81 mg stopped."
    cut=text.index("medicine:")
    records=[{"category":"lab","start":0,"end":cut-1},{"category":"medicine","start":cut,"end":len(text)}]
    d=document(text,records);q=document("What medications did the patient take?")
    f=features(d,q,lambda c:[])
    assert f["focus"]==[0.,1.]
    out=select(text,q["text"],f,len,"conservative65")
    assert "Aspirin 81 mg stopped" in out["context"]


def test_only_requested_category_is_not_filled_with_other_fields():
    assert pure_categories("Show only my complete medical history")==["history"]

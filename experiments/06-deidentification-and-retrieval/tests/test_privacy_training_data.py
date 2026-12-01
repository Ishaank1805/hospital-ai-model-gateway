import pytest
from clinical_gateway.privacy_training_data import inject_phi, privacy_cases

def test_exact_injection_and_negative_examples():
    r=inject_phi({'patient_id':'a','note':'Takes aspirin 0.5 mg daily.'}, {'person':'Alistair Finch','mrn':'AB123456','phone':'555-123-4567','location':'River Ward'},'header')
    assert all(0<=s<e<=len(r['note']) for s,e,l in r['phi_spans'])
    cases=privacy_cases([r])
    assert any(c['answers']['phi']=='PERSON' for c in cases)
    assert any(c['answers']['phi']=='NONE' and 'aspirin' in c['fields']['candidate'] for c in cases)

def test_partial_identifiers_are_not_mislabeled_as_non_phi():
    r=inject_phi({'patient_id':'a','note':'No fever.'},{'person':'Alistair Finch','mrn':'AB123456','phone':'555-123-4567','location':'River Ward'},'header')
    cases=privacy_cases([r],negative_limit=None)
    assert next(c for c in cases if c['fields']['candidate']=='Alistair')['answers']['phi']=='PERSON'

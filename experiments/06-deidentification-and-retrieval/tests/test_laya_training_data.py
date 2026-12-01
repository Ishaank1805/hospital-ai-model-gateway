import pytest
from clinical_gateway.laya_training_data import minimization_cases, assert_disjoint_patients

def test_medical_labels_and_no_answer_leak():
    rows=[dict(patient_id='a', task='qa', question='fever?', answer='SECRET', note='No fever. Has cough.', gold_spans=[[0,9]])]
    cases=minimization_cases(rows)
    assert [c['answers']['relevant'] for c in cases] == [True,False]
    assert set(cases[0]['fields']) == {'task','question','candidate'}
    assert 'SECRET' not in str(cases)
    assert cases[0]['group']=='a'

def test_overlap_rejected():
    with pytest.raises(ValueError,match='overlap'):
        assert_disjoint_patients({'train':[{'patient_id':'a'}],'test':[{'patient_id':'a'}]})

def test_bad_offsets_rejected():
    with pytest.raises(ValueError):
        minimization_cases([dict(patient_id='a',note='note',task='qa',question='q',gold_spans=[[0,99]])])

def test_relevance_schema_matches_inference():
    from clinical_gateway.laya_training_data import RELEVANCE
    from clinical_gateway.selection import LayaSelector
    class Capture:
        def predict(self,state,questions):
            assert questions['relevant']==RELEVANCE
            return {'answers':{'relevant':{'noul':.9}}}
    assert LayaSelector(len,agent=Capture()).select('No fever.','fever?','qa',256).text=='No fever.'

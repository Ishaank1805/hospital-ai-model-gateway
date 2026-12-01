import pytest
from clinical_gateway.laya_privacy import candidate_spans, LayaPrivacy

class Agent:
    def predict(self,state,questions):
        label='PERSON' if state['candidate']=='Alistair Finch' else 'NONE'
        return {'answers':{'phi':{'choice':label,'confidence':.99}}}

def test_profile_free_names_and_offsets():
    note='Alistair Finch takes 0.5 mg aspirin.'
    assert any(note[s.start:s.end]=='Alistair Finch' for s in candidate_spans(note))
    adapter=LayaPrivacy(agent=Agent())
    out=adapter.redact(note,{'patient_name':'aspirin'})
    assert 'Alistair Finch' not in out.text
    assert '0.5 mg aspirin.' in out.text
    assert out.spans[0].start==0 and out.spans[0].end==14

def test_empty_never_scores():
    assert LayaPrivacy(agent=object()).redact('').text==''

def test_invalid_score_fails():
    class Bad:
        def predict(self,*args):
            return {'answers':{'phi':{'choice':'PERSON','confidence':float('nan')}}}
    with pytest.raises(ValueError):
        LayaPrivacy(agent=Bad()).redact('Alistair')

def test_task_schema_matches_inference():
    from layaft.task import Task
    from clinical_gateway.laya_privacy import PHI_QUESTION
    assert Task.load('tasks/medical_privacy.yaml').laya['phi']==PHI_QUESTION

def test_gateway_factory_supports_laya():
    from clinical_gateway.privacy import make_privacy
    assert make_privacy('laya',agent=Agent()).redact('Alistair Finch').spans

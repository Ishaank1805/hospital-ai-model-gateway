import pytest
from clinical_gateway.laya_downstream import contexts_for

def test_selection_contexts_require_full_predictions():
    record={'patient_id':'a','note':'Full note','question':'q','task':'qa'}
    with pytest.raises(ValueError,match='missing'):
        contexts_for(record,'minimization',{}, {})

def test_privacy_keeps_cohort_and_uses_cached_text():
    r={'patient_id':'a','llm_injected_note':'John takes aspirin','reference_answer':'aspirin'}
    rows=contexts_for(r,'privacy',{'a':{'redaction':{'text':'[PERSON] takes aspirin'},'latency_ms':1}},
                              {'a':{'redaction':{'text':'[PERSON] takes aspirin'},'latency_ms':2}})
    assert rows['base_laya'][0]=='[PERSON] takes aspirin'
    assert rows['tuned_laya'][1]==2

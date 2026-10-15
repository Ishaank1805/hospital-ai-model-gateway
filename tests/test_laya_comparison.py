import pytest
from clinical_gateway.laya_comparison import compare_reports

def report(pid='a',complete=True):
    return {'complete':complete,'manifest':{'dataset_sha256':'abc','token_budget':256},
            'rows':[{'patient_id':pid,'method':'laya','input_tokens':10}], 'summary':{'laya':{'f1':.5}}}

def test_compare_requires_same_patients_and_completed_results():
    assert compare_reports(report(),report())['patients']==1
    with pytest.raises(ValueError,match='cohort'):compare_reports(report(),report('b'))
    with pytest.raises(ValueError,match='incomplete'):compare_reports(report(),report(complete=False))

def test_compare_rejects_duplicates():
    bad=report();bad['rows']*=2
    with pytest.raises(ValueError,match='duplicate'):compare_reports(bad,report())

import pytest
from clinical_gateway.experiment_state import RunState

def test_resume_and_failure_denominators(tmp_path):
    p=tmp_path/'r.json'
    state=RunState(p,{'dataset':'abc'},['a','b'])
    state.record('a',{'f1':1})
    assert not state.payload()['complete']
    resumed=RunState(p,{'dataset':'abc'},['a','b'])
    assert resumed.done('a')
    resumed.record('b',error='bad')
    out=resumed.payload()
    assert out['finished'] and not out['complete']
    assert out['requested']==2 and out['succeeded']==1 and out['failed']==1
    with pytest.raises(ValueError,match='identity'):
        RunState(p,{'dataset':'changed'},['a','b'])

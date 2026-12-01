"""Dependency-free checks usable before the ML environment is installed."""
import tempfile,unittest
from pathlib import Path
from clinical_gateway.selection import LayaSelector
from clinical_gateway.laya_training_data import minimization_cases,assert_disjoint_patients
from clinical_gateway.experiment_state import RunState

class ExperimentTests(unittest.TestCase):
    def test_label_and_state(self):
        cases=minimization_cases([dict(patient_id='a',note='No fever. Has cough.',question='fever?',task='qa',answer='SECRET',gold_spans=[[0,9]])])
        self.assertEqual([c['answers']['relevant'] for c in cases],[True,False])
        self.assertNotIn('SECRET',str(cases))
    def test_overlap(self):
        with self.assertRaises(ValueError):assert_disjoint_patients({'a':[{'patient_id':1}],'b':[{'patient_id':1}]})
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.json';state=RunState(p,{'x':1},['a','b'])
            state.record('a',{'ok':True});self.assertFalse(state.payload()['complete'])
            state=RunState(p,{'x':1},['a','b']);self.assertTrue(state.done('a'))
            state.record('b',error='failure');self.assertTrue(state.payload()['finished']);self.assertFalse(state.payload()['complete'])
            with self.assertRaises(ValueError):RunState(p,{'x':2},['a','b'])
    def test_gpu_parameter(self):
        import inspect
        self.assertIn('device',inspect.signature(LayaSelector).parameters)
    def test_retry_retains_successes(self):
        with tempfile.TemporaryDirectory() as d:
            state=RunState(Path(d)/'r.json',{},['a','b'])
            state.record('a',{'ok':True});state.record('b',error='temporary')
            state.retry_errors()
            self.assertTrue(state.done('a'));self.assertFalse(state.done('b'))
            state.record('b',{'ok':True});self.assertTrue(state.payload()['complete'])
    def test_original_ishaan_prompt_is_preserved(self):
        from clinical_gateway.laya_downstream import messages_for
        r={'question':'Which drug?'}
        messages=messages_for(r,'privacy','Takes aspirin.')
        self.assertEqual(messages[1]['content'],'Clinical Note:\nTakes aspirin.\n\nTask: Which drug?')
        self.assertIn('clinical decision support assistant',messages[0]['content'])

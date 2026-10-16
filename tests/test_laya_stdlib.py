import unittest
from clinical_gateway.laya_privacy import LayaPrivacy,candidate_spans
from clinical_gateway.privacy_training_data import inject_phi,privacy_cases

class PrivacyTests(unittest.TestCase):
    def test_profile_free_offsets(self):
        class Agent:
            def predict(self,state,questions):
                return {'answers':{'phi':{'choice':'PERSON' if state['candidate']=='Alistair Finch' else 'NONE','confidence':.99}}}
        note='Alistair Finch takes 0.5 mg aspirin.'
        result=LayaPrivacy(agent=Agent()).redact(note,{'patient_name':'aspirin'})
        self.assertNotIn('Alistair Finch',result.text)
        self.assertIn('0.5 mg aspirin.',result.text)
        self.assertEqual((result.spans[0].start,result.spans[0].end),(0,14))
    def test_partial_name_labels(self):
        r=inject_phi({'patient_id':'a','note':'No fever.'},{'person':'Alistair Finch','mrn':'AB123456','phone':'555-123-4567','location':'River Ward'},'header')
        cases=privacy_cases([r],negative_limit=None)
        self.assertEqual(next(c for c in cases if c['fields']['candidate']=='Alistair')['answers']['phi'],'PERSON')
        self.assertTrue(any(c['answers']['phi']=='NONE' and c['fields']['candidate']=='fever' for c in cases))
    def test_empty(self):self.assertEqual(LayaPrivacy(agent=object()).redact('').text,'')
    def test_invalid_probability(self):
        class Agent:
            def predict(self,*args):return {'answers':{'phi':{'choice':'PERSON','confidence':float('nan')}}}
        with self.assertRaises(ValueError):LayaPrivacy(agent=Agent()).redact('Alice')
    def test_email_and_phone_punctuation_candidates(self):
        note='Email alex@example.org or call +44 7700 900123.'
        spans={note[s.start:s.end] for s in candidate_spans(note)}
        self.assertIn('alex@example.org',spans)
        self.assertIn('+44 7700 900123',spans)
    def test_batched_candidates_preserve_order_and_mask(self):
        class Agent:
            def predict_batch(self,states,questions,batch_size):
                self.batch_size=batch_size
                return [{'answers':{'phi':{'choice':'PERSON' if s['candidate']=='Alistair Finch' else 'NONE','confidence':.99}}} for s in states]
        agent=Agent()
        result=LayaPrivacy(agent=agent,batch_size=16).redact('Alistair Finch takes aspirin.')
        self.assertEqual(agent.batch_size,16)
        self.assertEqual(result.text,'[PERSON] takes aspirin.')

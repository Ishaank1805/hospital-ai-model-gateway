"""Patient-grouped medical evidence decisions; inference fields exclude answers."""
import hashlib
from .contracts import Span, validate_spans
from .selection import sentence_spans

RELEVANCE = {'type':'noul', 'instructions':'Does the candidate sentence provide clinical evidence needed to answer the task question?',
             'criteria':{'true':'The candidate supports the requested clinical answer.',
                         'false':'The candidate is unrelated or only administrative information.'}}

def assert_disjoint_patients(splits):
    seen={}
    for name, records in splits.items():
        ids=[str(r['patient_id']) for r in records]
        if len(ids)!=len(set(ids)):
            raise ValueError(f'duplicate patient in {name}')
        for pid in ids:
            if pid in seen: raise ValueError(f'patient overlap: {pid} in {seen[pid]} and {name}')
            seen[pid]=name

def minimization_cases(records):
    cases=[]
    for r in records:
        note=r['note']; gold=[Span(*s) for s in r['gold_spans']]
        validate_spans(gold,len(note))
        truth={i for s in gold for i in range(s.start,s.end) if not note[i].isspace()}
        for s in sentence_spans(note):
            chars={i for i in range(s.start,s.end) if not note[i].isspace()}
            if not chars: continue
            pid=str(r['patient_id'])
            cases.append({'id':hashlib.sha256(f'{pid}:{s.start}:{s.end}'.encode()).hexdigest()[:24],
                'group':pid,'fields':{'task':r['task'],'question':r['question'],'candidate':note[s.start:s.end]},
                'answers':{'relevant':len(chars & truth)/len(chars)>=.5}})
    return cases

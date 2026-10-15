"""Exact synthetic PHI labels; never seeded from benchmark profiles."""
import hashlib,random
from .laya_privacy import candidate_spans,candidate_state

def inject_phi(record,identity,template):
    fields=[('person','PERSON'),('mrn','MRN'),('phone','PHONE'),('location','LOCATION')]
    templates={
      'header':['Patient: ','Medical record: ','Telephone: ','Hospital ward: '],
      'inline':['Care was provided to ','The patient identifier is ','The family can be reached at ','The location is '],
      'footer':['Signed for ','Record reference: ','Callback: ','Service location: '],
      'validation':['Individual: ','File code: ','Contact telephone: ','Treatment ward: '],
      'validation_inline':['We reviewed the case of ','Tracking code ','Please call ','Currently at ']}
    if template not in templates:raise ValueError('unknown injection template')
    note='';spans=[]
    for (key,label),prefix in zip(fields,templates[template]):
        value=identity[key];note+=prefix;start=len(note);note+=value
        spans.append([start,len(note),label]);note+='\n'
    note+=record['note']
    if identity.get('email'):
        note+='\nEmail: ';start=len(note);note+=identity['email']
        spans.append([start,len(note),'EMAIL'])
    return {'patient_id':record['patient_id'],'note':note,'phi_spans':spans,'template':template}

def privacy_cases(records,negative_limit=40,seed=20260923):
    out=[]
    for r in records:
        positives=[];negatives=[];gold={(s,e):label for s,e,label in r['phi_spans']}
        pid=str(r['patient_id'])
        for s in candidate_spans(r['note']):
            label=next((label for (start,end),label in gold.items() if start<=s.start and s.end<=end),'NONE')
            case={'id':hashlib.sha256(f'{pid}:{s.start}:{s.end}'.encode()).hexdigest()[:24],
                  'group':pid,'fields':candidate_state(r['note'],s),'answers':{'phi':label}}
            (positives if label!='NONE' else negatives).append(case)
        if negative_limit is not None:
            rng=random.Random(f'{seed}:{pid}')
            negatives=rng.sample(negatives,min(negative_limit,len(negatives)))
        out.extend(positives+negatives)
    return out

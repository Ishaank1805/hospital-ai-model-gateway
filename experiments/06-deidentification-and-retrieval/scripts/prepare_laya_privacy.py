"""Medical synthetic PHI train/validation, excluding all benchmark patients."""
import hashlib,json,random,subprocess
from pathlib import Path
from clinical_gateway.reporting import read_jsonl,write_report
from clinical_gateway.privacy_training_data import inject_phi,privacy_cases
SOURCE='fb933ed79ef6607c817cf48ae8698aafbd4f78f8'

def main():
    out=Path('data/laya_generated');out.mkdir(parents=True,exist_ok=True)
    source=subprocess.check_output(['git','show',f'{SOURCE}:data/selector_train.jsonl'])
    training=[json.loads(s) for s in source.splitlines()]
    tests=read_jsonl('data/summarization_pilot_llm_injected.jsonl')+read_jsonl('data/privacy_fixtures.jsonl')
    excluded={str(r['patient_id']) for r in tests}
    benchmark_identifiers={str(v).casefold() for r in tests for v in r.get('synthetic_profile',{}).values() if isinstance(v,str)}
    benchmark_identifiers.update(r['note'][s:e].casefold() for r in tests if 'phi_spans' in r for s,e,_ in r['phi_spans'])
    notes=[r for r in training if str(r['patient_id']) not in excluded]
    notes.sort(key=lambda r:hashlib.sha256(str(r['patient_id']).encode()).hexdigest())
    # Entire patient and identity/template pools are independent across these sets.
    nval=max(2,len(notes)//10)
    split_rows={'train':notes[:-nval], 'validation':notes[-nval:-(nval//2)], 'calibration':notes[-(nval//2):]}
    summaries={};identities={}
    firsts={'train':['Aarav','Sanjay','Meera','Priya','Rahul','Anita','Vikram','Kavya','Daniel','Alice','Omar','Fatima'],
            'validation':['Elena','Marcus','Nadia','Oliver','Grace','Samuel'],
            'calibration':['Amelia','Isaac','Hassan','Lucia','Maya','Oscar']}
    lasts={'train':['Kapoor','Sharma','Menon','Desai','Rao','Patel','Chandra','Varma','Bennett','Morgan','Santos','Farooq'],
           'validation':['Whitaker','Nowak','Petrov','Reyes','Fischer','Larsen'],
           'calibration':['Sullivan','Keller','Navarro','Haddad','Costa','Morris']}
    for si,(name,rows) in enumerate(split_rows.items()):
        rng=random.Random(20260923+si);injected=[];pool=[]
        for i,r in enumerate(rows):
            identity={'person':rng.choice(firsts[name])+' '+rng.choice(lasts[name]),
              'mrn':f'{["TR","VA","CA"][si]}{i+100000:07d}',
              'phone':f'{["555","556","557"][si]}-{i//10000+100:03d}-{i%10000:04d}',
              'location':f'{["Cedar","Willow","Juniper"][si]} Ward {i%20+1}',
              'email':f'{name}{i}@{name}.invalid'}
            while identity['person'].casefold() in benchmark_identifiers:
                identity['person']=rng.choice(firsts[name])+' '+rng.choice(lasts[name])
            if any(v.casefold() in benchmark_identifiers for v in identity.values()):
                raise ValueError('synthetic identity collides with held-out benchmark identifier')
            pool.extend(identity.values())
            template=(['header','inline','footer'][i%3] if name=='train' else 'validation' if name=='validation' else 'validation_inline')
            injected.append(inject_phi(r,identity,template))
        identities[name]=set(pool)
        cases=privacy_cases(injected)
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
        summaries[name]={'patients':len(rows),'patient_ids':[r['patient_id'] for r in rows],'cases':len(cases),
                         'positives':sum(c['answers']['phi']!='NONE' for c in cases)}
    for i,a in enumerate(identities):
        for b in list(identities)[:i]:
            if identities[a]&identities[b]:raise ValueError('synthetic identity overlap')
    write_report('reports/laya_privacy_training_sources.json',{'source_commit':SOURCE,'source_sha256':hashlib.sha256(source).hexdigest(),
        'excluded_benchmark_patient_ids':sorted(excluded),'splits':summaries,'seed':20260923,'negative_candidates_per_patient':40})
if __name__=='__main__':main()

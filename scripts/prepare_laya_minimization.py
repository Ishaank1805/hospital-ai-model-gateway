"""Import immutable medical splits and prepare typed evidence supervision."""
import hashlib,json,subprocess
from pathlib import Path
from clinical_gateway.reporting import read_jsonl,write_report
from clinical_gateway.laya_training_data import minimization_cases,assert_disjoint_patients
SOURCE='fb933ed79ef6607c817cf48ae8698aafbd4f78f8'

def main():
    root=Path('data/laya_generated');root.mkdir(parents=True,exist_ok=True)
    sources={}
    for name in ('selector_train_hybrid','selector_val_hybrid','selector_gold_curated_test'):
        data=subprocess.check_output(['git','show',f'{SOURCE}:data/{name}.jsonl'])
        Path(f'data/{name}.jsonl').write_bytes(data)
        sources[name]={'commit':SOURCE,'sha256':hashlib.sha256(data).hexdigest()}
    train=read_jsonl('data/selector_train_hybrid.jsonl'); val=read_jsonl('data/selector_val_hybrid.jsonl')
    test=read_jsonl('data/selector_test.jsonl'); curated=read_jsonl('data/selector_gold_curated_test.jsonl')
    assert_disjoint_patients({'train':train,'validation':val,'test':test})
    if not {str(r['patient_id']) for r in curated}<={str(r['patient_id']) for r in test}:
        raise ValueError('curated cohort is not a subset of held-out test')
    ordered=sorted(val,key=lambda r:hashlib.sha256(str(r['patient_id']).encode()).hexdigest())
    counts={}
    for name,rows in [('train',train),('validation',ordered[:150]),('calibration',ordered[150:])]:
        cases=minimization_cases(rows)
        (root/f'{name}_notes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (root/f'{name}.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
        counts[name]={'patients':len(rows),'patient_ids':[r['patient_id'] for r in rows],
                     'cases':len(cases),'positive':sum(c['answers']['relevant'] for c in cases)}
    write_report('reports/laya_experiment_sources.json',{'source_commit':SOURCE,'assets':sources,'splits':counts,
        'label_policy':'at least 50% nonwhitespace candidate characters overlap gold evidence'})
if __name__=='__main__':main()

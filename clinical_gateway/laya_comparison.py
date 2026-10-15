"""Strict paired comparisons; incomplete reports never support winner claims."""
def compare_reports(base,tuned):
    if not base.get('complete') or not tuned.get('complete'):raise ValueError('incomplete paired experiment')
    if base['manifest']['dataset_sha256']!=tuned['manifest']['dataset_sha256']:raise ValueError('dataset hash mismatch')
    def index(report):
        rows=[r for r in report['rows'] if r['method']=='laya']
        result={str(r['patient_id']):r for r in rows}
        if len(result)!=len(rows):raise ValueError('duplicate paired patient')
        return result
    a,b=index(base),index(tuned)
    if a.keys()!=b.keys():raise ValueError('patient cohort mismatch')
    for pid in a:
        if a[pid].get('input_tokens')!=b[pid].get('input_tokens'):raise ValueError('tokenizer mismatch')
    if base['manifest'].get('token_budget')!=tuned['manifest'].get('token_budget'):raise ValueError('budget mismatch')
    for key in ('tokenizer_files','protocol_files'):
        if base['manifest'].get(key)!=tuned['manifest'].get(key):raise ValueError(f'{key} mismatch')
    metrics={}
    for key in base['summary']['laya']:
        x=base['summary']['laya'][key];y=tuned['summary']['laya'].get(key)
        if isinstance(x,(int,float)) and isinstance(y,(int,float)):
            metrics[key]={'base':x,'tuned':y,'delta':y-x}
    return {'patients':len(a),'paired_patient_ids':sorted(a),'metrics':metrics,'complete':True,
            'base_manifest':base['manifest'],'tuned_manifest':tuned['manifest']}

"""Resumable full privacy evaluation using existing clinical_gateway metrics."""
import argparse,hashlib,os,statistics,time
from dataclasses import asdict
from pathlib import Path
from clinical_gateway.benchmark_privacy import evaluate_record,profile_annotations
from clinical_gateway.contracts import Span,PrivacyResult
from clinical_gateway.experiment_state import RunState
from clinical_gateway.laya_privacy import LayaPrivacy,candidate_spans
from clinical_gateway.reporting import read_jsonl,write_report,manifest,file_hashes

class CachedAdapter:
    def __init__(self,result):self.result=result
    def redact(self,*args):return self.result

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--model-path',required=True)
    p.add_argument('--output',required=True);p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--limit',type=int);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run through SLURM')
    import torch
    torch.set_num_threads(1)
    records=read_jsonl(a.dataset)
    if a.limit:records=records[:a.limit]
    if not records:raise ValueError('empty dataset')
    begin=time.perf_counter()
    adapter=LayaPrivacy(model_path=a.model_path,device='cuda',threshold=a.threshold)
    torch.cuda.synchronize();initialization_ms=(time.perf_counter()-begin)*1000
    adapter.redact('No fever. Takes 0.5 mg daily.')
    torch.cuda.synchronize()
    identity=manifest(a.dataset,vars(a));identity.pop('created_utc')
    identity['model_sha256']=hashlib.sha256((Path(a.model_path)/'model.safetensors').read_bytes()).hexdigest()
    identity['model_configuration_files']=file_hashes(a.model_path)
    identity['protocol_files']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
        ('clinical_gateway/laya_privacy.py','clinical_gateway/benchmark_privacy.py','scripts/run_laya_privacy.py')}
    state=RunState(a.output+'.progress.json',identity,[r['patient_id'] for r in records])
    state.retry_errors()
    def emit():
        rows=list(state.results.values());fields=('precision','recall','f1','exact_entity_recall','known_identifier_residual_rate',
            'partially_unredacted_identifier_rate','clinical_text_preservation','latency_ms','candidate_exact_entity_recall')
        summary={key:statistics.mean(row[key] for row in rows if row.get(key) is not None)
                 if any(row.get(key) is not None for row in rows) else None for key in fields}
        status=state.payload()
        write_report(a.output,{'manifest':identity,'summary':{'laya':summary},'rows':rows,'initialization_ms':initialization_ms,
            **{k:status[k] for k in ('complete','finished','requested','succeeded','failed')},'failures':state.errors})
    for i,r in enumerate(records):
        if state.done(r['patient_id']):continue
        try:
            text=r['note'] if 'phi_spans' in r else r['llm_injected_note']
            begin=time.perf_counter();result=adapter.redact(text);torch.cuda.synchronize()
            elapsed=(time.perf_counter()-begin)*1000
            row=evaluate_record(r,CachedAdapter(result));row['latency_ms']=elapsed
            row['redaction']=asdict(result)
            gold=[Span(*s) for s in r['phi_spans']] if 'phi_spans' in r else profile_annotations(r)
            candidates={(s.start,s.end) for s in candidate_spans(text)}
            row['candidate_exact_entity_recall']=sum((s.start,s.end) in candidates for s in gold)/len(gold) if gold else 1
            state.record(r['patient_id'],row)
        except (ValueError,RuntimeError) as e:
            if 'out of memory' in str(e).lower():raise
            state.record(r['patient_id'],error=str(e))
        emit()
        print(f'privacy {i+1}/{len(records)} success={len(state.results)} failed={len(state.errors)}',flush=True)
    emit()
    if state.errors:raise RuntimeError('Privacy run contains failed patients')
if __name__=='__main__':main()

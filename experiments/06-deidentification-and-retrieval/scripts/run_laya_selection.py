"""Resumable original Laya selection protocol on full medical cohorts."""
import argparse,hashlib,os,time
from dataclasses import asdict
from pathlib import Path
from clinical_gateway.contracts import Span
from clinical_gateway.selection import LayaSelector,FullSelector,LexicalSelector
from clinical_gateway.metrics import span_metrics
from clinical_gateway.benchmark_selection import summarize,historical_comparison
from clinical_gateway.experiment_state import RunState
from clinical_gateway.reporting import read_jsonl,write_report,manifest,file_hashes

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--model-path',required=True)
    p.add_argument('--output',required=True);p.add_argument('--threshold',type=float,default=.4)
    p.add_argument('--threshold-file');p.add_argument('--limit',type=int)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run through SLURM')
    if a.threshold_file:
        import json
        a.threshold=json.loads(Path(a.threshold_file).read_text())['selected_threshold']
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    records=read_jsonl(a.dataset)
    if a.limit:records=records[:a.limit]
    if not records:raise ValueError('empty dataset')
    tok=AutoTokenizer.from_pretrained('.cache/qa_tokenizer',local_files_only=True)
    counter=lambda text:len(tok.encode(text,add_special_tokens=False))
    start=time.perf_counter();selector=LayaSelector(counter,model_path=a.model_path,device='cuda',threshold=a.threshold)
    torch.cuda.synchronize()
    initialization_ms=(time.perf_counter()-start)*1000
    selector.select('No fever.','Is fever present?','Question Answering',256)
    torch.cuda.synchronize()
    identity=manifest(a.dataset,vars(a));identity.pop('created_utc')
    identity['model_sha256']=hashlib.sha256((Path(a.model_path)/'model.safetensors').read_bytes()).hexdigest()
    identity['model_configuration_files']=file_hashes(a.model_path)
    identity['tokenizer_files']=file_hashes('.cache/qa_tokenizer')
    identity['protocol_files']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
        ('clinical_gateway/selection.py','clinical_gateway/metrics.py','scripts/run_laya_selection.py')}
    identity['token_budget']=256
    state=RunState(a.output+'.progress.json',identity,[r['patient_id'] for r in records])
    state.retry_errors()
    def emit():
        allrows=[row for batch in state.results.values() for row in batch];status=state.payload()
        report={'manifest':identity,'summary':summarize(allrows),'rows':allrows,'initialization_ms':initialization_ms,
                'failures':state.errors,**{k:status[k] for k in ('complete','finished','requested','succeeded','failed')}}
        if Path(a.dataset).name=='selector_test.jsonl':report['historical_comparison']=historical_comparison(allrows,'baselines/reports/selector_evaluation_results.csv')
        write_report(a.output,report)
    for i,r in enumerate(records):
        if state.done(r['patient_id']):continue
        try:
            rows=[]
            for method in (FullSelector(counter),LexicalSelector(counter),selector):
                start=time.perf_counter();selection=method.select(r['note'],r['question'],r['task'],256);torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
                original=counter(r['note']);scores=span_metrics(selection.spans,[Span(*s) for s in r['gold_spans']],len(r['note']))
                rows.append({'patient_id':r['patient_id'],'task':r['task'],'method':method.name,**scores,
                    'char_reduction_pct':100*(1-len(selection.text)/max(1,len(r['note']))),
                    'token_reduction_pct':100*(1-selection.token_count/max(1,original)),
                    'input_tokens':original,'selected_tokens':selection.token_count,'latency_ms':elapsed,
                    'empty':not bool(selection.text),'budget_exceeded':selection.token_count>256,'selection':asdict(selection)})
            state.record(r['patient_id'],rows)
        except (ValueError,RuntimeError) as e:
            if 'out of memory' in str(e).lower():raise
            state.record(r['patient_id'],error=str(e))
        emit()
        print(f'selection {i+1}/{len(records)}, failures={len(state.errors)}',flush=True)
    emit()
    if state.errors:raise RuntimeError('Selection run contains failed patients')
if __name__=='__main__':main()

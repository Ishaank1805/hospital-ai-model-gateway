"""Paired Qwen2.5-3B evaluation from measured base/tuned transformations."""
import argparse,hashlib,json,os,statistics,time
from pathlib import Path
from clinical_gateway.laya_downstream import contexts_for,messages_for
from clinical_gateway.benchmark_qa import utility_metrics
from clinical_gateway.benchmark_privacy import profile_annotations
from clinical_gateway.benchmark_privacy_outputs import exposed_identifiers
from clinical_gateway.experiment_state import RunState
from clinical_gateway.reporting import read_jsonl,write_report,manifest
from baselines.clinical_fact_local import ClinicalFactEvaluator
from baselines.ishaan_downstream_metrics import compute_qa_metrics,check_privacy_leakage_llm

MODEL='Qwen/Qwen2.5-3B-Instruct';REVISION='aa8e72537993ba99e69dfaafa59ed015b17504d1'

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['privacy','minimization'],required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--base-report',required=True)
    p.add_argument('--tuned-report',required=True);p.add_argument('--output',required=True)
    p.add_argument('--max-new-tokens',type=int);a=p.parse_args()
    if a.max_new_tokens is None:a.max_new_tokens=100 if a.mode=='minimization' else 256
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run through SLURM')
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from rouge_score import rouge_scorer
    torch.set_num_threads(1)
    data=read_jsonl(a.dataset);reports=[json.loads(Path(x).read_text()) for x in (a.base_report,a.tuned_report)]
    identity=manifest(a.dataset,vars(a));identity.pop('created_utc')
    identity.update(model=MODEL,revision=REVISION,slurm_protocol='local deterministic generation; offline clinical-fact scoring')
    identity['report_hashes']={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in (a.base_report,a.tuned_report)}
    identity['protocol_files']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
        ('clinical_gateway/laya_downstream.py','baselines/clinical_fact_local.py','baselines/ishaan_downstream_metrics.py','scripts/run_laya_downstream.py')}
    predictions=[]
    for report in reports:
        if not report.get('complete'):raise ValueError('incomplete transformation report')
        if report['manifest']['dataset_sha256']!=identity['dataset_sha256']:raise ValueError('dataset hash mismatch')
        predictions.append({str(r['patient_id']):r for r in report['rows'] if r['method']=='laya'})
    requests=[f'{r["patient_id"]}:{method}' for r in data for method in contexts_for(r,a.mode,*predictions)]
    state=RunState(a.output+'.progress.json',identity,requests)
    state.retry_errors()
    def emit():
        rows=list(state.results.values());status=state.payload();summary={}
        for name in sorted({row['method'] for row in rows}):
            group=[row for row in rows if row['method']==name]
            fields=[k for k,v in group[0].items() if isinstance(v,(int,float)) and k!='patient_id']
            summary[name]={k:statistics.mean(row[k] for row in group) for k in fields}
            summary[name]['patients']=len(group)
        write_report(a.output,{'manifest':identity,'summary':summary,'rows':rows,'failures':state.errors,
                   **{k:status[k] for k in ('complete','finished','requested','succeeded','failed')}})
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16).to('cuda').eval()
    scorer=rouge_scorer.RougeScorer(['rouge1','rougeL'],use_stemmer=True)
    clinical=ClinicalFactEvaluator(openrouter_client=object())
    for r in data:
        if a.mode=='minimization':reference=r['answer']
        else:reference=r.get('reference_answer') or ' '.join(r.get('protected_clinical_text',[]))
        for method,(context,overhead) in contexts_for(r,a.mode,*predictions).items():
            key=f'{r["patient_id"]}:{method}'
            if state.done(key):continue
            try:
                messages=messages_for(r,a.mode,context)
                prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                inputs=tokenizer(prompt,return_tensors='pt').to('cuda');begin=time.perf_counter()
                if context:
                    with torch.inference_mode():
                        output=model.generate(**inputs,max_new_tokens=a.max_new_tokens,do_sample=False,
                            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                            eos_token_id=tokenizer.eos_token_id)
                    new=output[0,inputs['input_ids'].shape[1]:];answer=tokenizer.decode(new,skip_special_tokens=True)
                    output_tokens=len(new);input_tokens=inputs['input_ids'].shape[1]
                else:answer='Insufficient evidence.';input_tokens=output_tokens=0
                torch.cuda.synchronize();generation_ms=(time.perf_counter()-begin)*1000
                rouge=scorer.score(reference,answer)
                row={'patient_id':r['patient_id'],'task':r.get('task','summary'),'method':method,'answer':answer,
                     **utility_metrics(answer,reference),'rouge1':rouge['rouge1'].fmeasure,'rougeL':rouge['rougeL'].fmeasure,
                     **clinical.evaluate_sample(reference,answer,use_llm=False),
                     'input_tokens':input_tokens,'output_tokens':output_tokens,'preprocessing_ms':overhead,
                     'generation_ms':generation_ms,'total_ms':overhead+generation_ms,'empty_selection':not bool(context),
                     'generation_hit_limit':output_tokens==a.max_new_tokens}
                row.update({'ishaan_'+k:v for k,v in compute_qa_metrics(answer,reference).items()})
                if a.mode=='privacy':
                    note=r.get('llm_injected_note',r.get('note',''))
                    spans=r['phi_spans'] if 'phi_spans' in r else [(s.start,s.end,s.label) for s in profile_annotations(r)]
                    leaks=exposed_identifiers(answer,[(note[s:e],label) for s,e,label in spans])
                    row.update(known_identifier_output_leak=any(leaks),leaked_identifier_count=sum(leaks),known_identifiers=len(leaks))
                    archive_leak,archive_details=check_privacy_leakage_llm(answer,r.get('synthetic_profile',{}))
                    row.update(ishaan_privacy_leaked=archive_leak,ishaan_leaked_entities=archive_details)
                state.record(key,row)
            except (ValueError,RuntimeError) as e:
                if 'out of memory' in str(e).lower():raise
                state.record(key,error=str(e))
            emit()
            print(f'downstream {len(state.results)}/{len(requests)} failures={len(state.errors)}',flush=True)
    emit()
    if state.errors:raise RuntimeError('Downstream run contains failures')
if __name__=='__main__':main()

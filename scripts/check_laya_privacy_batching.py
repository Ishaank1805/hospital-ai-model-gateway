"""Verify real sequential/batched probabilities before changing the full run."""
import hashlib,json,os,time
from pathlib import Path
import torch
from clinical_gateway.laya_privacy import LayaPrivacy,candidate_spans,candidate_state,PHI_QUESTION
from clinical_gateway.reporting import read_jsonl,write_report
if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run through SLURM')
torch.set_num_threads(1)
model_path=json.loads(Path('.cache/models.json').read_text())['laya']
adapter=LayaPrivacy(model_path=model_path,device='cuda',batch_size=1)
records=read_jsonl('data/privacy_fixtures.jsonl')[:3]+read_jsonl('data/summarization_pilot_llm_injected.jsonl')[:2]
states=[]
for r in records:
 text=r.get('note',r.get('llm_injected_note'))
 spans=candidate_spans(text);stride=max(1,len(spans)//32)
 states.extend(candidate_state(text,s) for s in spans[::stride][:32])
start=time.perf_counter()
single=[adapter.agent.predict(s,{'phi':PHI_QUESTION}) for s in states]
torch.cuda.synchronize();single_seconds=time.perf_counter()-start
start=time.perf_counter()
batched=adapter.agent.predict_batch(states,{'phi':PHI_QUESTION},batch_size=16)
torch.cuda.synchronize();batch_seconds=time.perf_counter()-start
max_difference=max(abs(a['answers']['phi']['probabilities'][key]-b['answers']['phi']['probabilities'][key])
 for a,b in zip(single,batched) for key in PHI_QUESTION['criteria'])
agreement=sum(a['answers']['phi']['choice']==b['answers']['phi']['choice'] for a,b in zip(single,batched))/len(states)
report={'states':len(states),'precision':adapter.precision,'max_absolute_probability_difference':max_difference,'choice_agreement':agreement,
        'single_seconds':single_seconds,'batch_seconds':batch_seconds,'batch_size':16,
        'gpu':torch.cuda.get_device_name(),'slurm_job_id':os.environ['SLURM_JOB_ID'],
        'weights_sha256':hashlib.sha256((Path(model_path)/'model.safetensors').read_bytes()).hexdigest(),
        'complete':max_difference<=.005 and agreement>=.99}
write_report('reports/laya_privacy_batch_verification.json',report)
print(json.dumps(report,indent=2),flush=True)
if not report['complete']:raise RuntimeError('Batched predictions failed predeclared numerical agreement checks')

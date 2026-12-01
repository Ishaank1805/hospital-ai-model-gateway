"""Audit serialized training lengths without loading weights or using the test set."""
import json
from pathlib import Path
from laya.agent import Agent,_load_tokenizer
from laya.common import build_sequence
from layaft.task import Task
from clinical_gateway.reporting import write_report
base=Path('.cache/huggingface/hub/models--convaiinnovations--laya/snapshots/7b928d828b7b0e022f929d9bd2e44165aa270148')
cfg=json.loads((base/'rl_agent_config.json').read_text())
tok=_load_tokenizer(str(base/'tokenizer'),cfg)
results={}
for root,taskname,limit in [(Path('.'),'medical_minimization',1024),(Path('../laya-privacy-redaction'),'medical_privacy',512)]:
    task=Task.load(root/'tasks'/f'{taskname}.yaml');lengths=[];over=[]
    for split in ('train','validation','calibration'):
        cases=task.read_cases(root/'data/laya_generated'/f'{split}.jsonl')
        for c in cases:
            question=next(iter(task.laya_for(c).values()))
            ids,_=build_sequence(tok,task.state(c),Agent._to_internal(question),max_len=1000000,head_max_len=cfg['head_max_len'])
            lengths.append(len(ids))
            if len(ids)>limit:over.append({'id':c['id'],'length':len(ids)})
    results[taskname]={'cases':len(lengths),'max_sequence_tokens':max(lengths),'configured_limit':limit,'over_limit':over}
    print(taskname,results[taskname]['cases'],'max',max(lengths),'over',len(over),flush=True)
write_report('reports/laya_token_preflight.json',results)

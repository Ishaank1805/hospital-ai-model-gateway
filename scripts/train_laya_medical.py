"""Laya-Finetune RLCD with explicit patient splits; no generated teacher labels."""
import argparse,hashlib,json,os,random,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',default='tasks/medical_minimization.yaml')
    p.add_argument('--train',default='data/laya_generated/train.jsonl')
    p.add_argument('--validation',default='data/laya_generated/validation.jsonl')
    p.add_argument('--calibration',default='data/laya_generated/calibration.jsonl')
    p.add_argument('--base-path',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=20260923);p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if not (os.environ.get('SLURM_JOB_ID') or a.task.endswith('rag_usefulness.yaml')):raise RuntimeError('Run through SLURM')  # rag_usefulness runs on the shared 4090 host
    import torch,numpy as np,laya
    from layaft.task import Task
    from layaft.train.rlcd import Trainer
    from layaft.train.calibrate import calibrate
    from laya.common import build_sequence
    from safetensors.torch import save_file
    from clinical_gateway.reporting import write_report
    class RecordedTrainer(Trainer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.validation_history=[]
        def val_loss(self,items):
            value=super().val_loss(items)
            self.validation_history.append(float(value))
            return value
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    task=Task.load(a.task)
    splits=[task.read_cases(x) for x in (a.train,a.validation,a.calibration)]
    groups=[{str(c['group']) for c in s} for s in splits]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError('patient overlap')
    if any(not s for s in splits):raise ValueError('empty training split')
    if a.smoke:splits=[s[:8] for s in splits]
    agent=laya.load(a.base_path,device='cuda')
    if not str(agent.device).startswith('cuda'):raise RuntimeError('Training checkpoint did not load on CUDA')
    # The historical selection adapter uses 1024 even though this checkpoint ships max_len=512.
    if task.name in ('medical_minimization','rag_usefulness'):agent.cfg['max_len']=1024
    # CUDA FP16 GradScaler may skip initial updates while lowering its scale.
    # Multiple tiny epochs let the smoke check require an actual changed weight.
    cfg={'epochs':16 if a.smoke else a.epochs,'tokens_per_batch':2048,'grad_accum':8,'freeze_layers':0}
    # 2080 Ti has 11 GB; token budget 2048 bounds padded activation memory.
    rejected=[]
    for split in splits:
        for c in split:
            for question in task.laya_for(c).values():
                ids,_=build_sequence(agent.tok,task.state(c),agent._to_internal(question),max_len=1000000,
                                     head_max_len=agent.cfg['head_max_len'])
                if len(ids)>agent.cfg['max_len']:rejected.append(c['id'])
    if rejected:raise ValueError(f'Training would truncate {len(rejected)} cases: {rejected[:8]}')
    trainer=RecordedTrainer(agent,cfg,a.seed)
    items=[trainer.items(s,task,{}) for s in splits]
    before=trainer.snapshot() if a.smoke else None
    loss,improved=trainer.train(items[0],items[1])
    changed=any(not torch.equal(before[k],v) for k,v in trainer.snapshot().items()) if a.smoke else None
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    report={'args':vars(a),'config':cfg,'best_validation_ce':loss,'improved':improved,'smoke_weights_changed':changed,
            'cases':dict(zip(('train','validation','calibration'),map(len,splits))),
            'source_hashes':{x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in (a.train,a.validation,a.calibration,a.task)},
            'gpu':torch.cuda.get_device_name(),'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    report['context_limit']=agent.cfg['max_len']
    report['base_weights_sha256']=hashlib.sha256((Path(a.base_path)/'model.safetensors').read_bytes()).hexdigest()
    report['trainer_source_revision']='398db7fb6e793fe9fbefd08afe89bc2e328eda77'
    report['validation_history']=trainer.validation_history
    if a.smoke:
        report['complete']=bool(changed)
        write_report(out/'training.json',report)
        if not changed:raise RuntimeError('No weight update in smoke training')
        return
    if not improved:
        report['complete']=False;write_report(out/'training.json',report)
        raise RuntimeError('No epoch improved validation; no fine-tuned checkpoint exported')
    temps=calibrate(trainer,items[2])
    shutil.copytree(a.base_path,out,dirs_exist_ok=True,ignore=shutil.ignore_patterns('model.safetensors','rl_agent_config.json'))
    save_file({k:v.contiguous() for k,v in trainer.snapshot().items()},str(out/'model.safetensors'))
    model_cfg={**agent.cfg,'temperature':temps,'fine_tuned':True,'fine_tuned_from':a.base_path}
    model_cfg.pop('temperature_by_options',None)
    write_report(out/'rl_agent_config.json',model_cfg)
    case=splits[1][0];expected=agent.predict(task.state(case),task.laya_for(case))['answers']
    agent.model.to('cpu');del trainer;torch.cuda.empty_cache()
    loaded=laya.load(str(out),device='cuda')
    actual=loaded.predict(task.state(case),task.laya_for(case))['answers']
    # Saved weights use FP16, so compare decisions and probabilities at a documented tolerance.
    report['reload_check']={'expected':expected,'actual':actual}
    for key in expected:
        for field in ('choice','noul'):
            if field in expected[key]:
                if field=='choice' and expected[key][field]!=actual[key][field]:raise RuntimeError('Reload decision differs')
                if field=='noul' and abs(expected[key][field]-actual[key][field])>.005:raise RuntimeError('Reload probability differs')
    report['complete']=True;write_report(out/'training.json',report)
if __name__=='__main__':main()

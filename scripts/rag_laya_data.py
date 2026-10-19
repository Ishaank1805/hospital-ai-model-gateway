"""Turn usefulness labels (scripts/rag_label.py) into Laya-Finetune cases for tasks/rag_usefulness.yaml.

A passage is useful (true) when it raised Qwen's probability of the correct answer by at least RAG_POS (default 0.1).
Splits are by question (Laya's `group`) in SHA-256 order: 5% checkpoint validation, 5% calibration, 90% train.
Train keeps every useful and every harmful (delta <= -RAG_POS) passage plus a seeded sample of the near-zero ones,
as many as the useful ones; validation and calibration keep every candidate, matching what the reranker sees at
inference. Laya reads the question without its options, as a gateway query would arrive. Cases longer than the
1,024-token context the training script uses are dropped and counted.
"""
import hashlib,json,os,random
from pathlib import Path
from clinical_gateway.rag import laya_passage,load_snippets

ROOT=Path('rag');OUT=ROOT/'laya';MAX_LEN=1024;SEED=20260923

def main():
    pos=float(os.environ.get('RAG_POS',.1))
    import laya
    from laya.common import build_sequence
    from layaft.task import Task
    task=Task.load('src/tasks/rag_usefulness.yaml' if Path('src/tasks').exists() else 'tasks/rag_usefulness.yaml')
    agent=laya.load(str(ROOT/'models/laya'),device='cpu');question=agent._to_internal(task.laya['useful'])
    questions={json.loads(l)['id']:json.loads(l)['question'] for l in open(ROOT/'runs/medqa_train_candidates.jsonl')}
    labels=sorted(map(json.loads,open(ROOT/'runs/medqa_train_labels.jsonl')),key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
    n=len(labels);splits={'validation':labels[:n//20],'calibration':labels[n//20:n//10],'train':labels[n//10:]}
    text=load_snippets(ROOT);rng=random.Random(SEED);OUT.mkdir(parents=True,exist_ok=True);report={'positive_delta':pos,'splits':{}}
    for name,rows in splits.items():
        cases=[{'id':f'{r["id"]}:{c["id"]}','group':r['id'],'delta':c['delta'],
                'fields':{'question':questions[r['id']],'passage':laya_passage(text[c['id']])},'answers':{'useful':c['delta']>=pos}}
               for r in rows for c in r['candidates']]
        if name=='train':
            neutral=[c for c in cases if -pos<c['delta']<pos];useful=sum(c['answers']['useful'] for c in cases)
            keep={c['id'] for c in rng.sample(neutral,min(useful,len(neutral)))}
            cases=[c for c in cases if not -pos<c['delta']<pos or c['id'] in keep]
        fits=[c for c in cases if len(build_sequence(agent.tok,task.state(c),question,max_len=1000000,head_max_len=agent.cfg['head_max_len'])[0])<=MAX_LEN]
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in fits))
        report['splits'][name]={'questions':len(rows),'cases':len(fits),'useful':sum(c['answers']['useful'] for c in fits),
                                'dropped_overlong':len(cases)-len(fits)}
    (OUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

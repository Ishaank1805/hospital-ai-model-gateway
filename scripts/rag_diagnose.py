"""Two checks on why fine-tuned Laya made MIRAGE worse.

1. Did Laya learn its labels? On the 284 held-out validation questions (all 50 BM25 candidates, labels known),
   compare Laya, MedCPT and BM25 as rankers of the usefulness labels: AUC for "useful" (delta >= 0.1), and the mean
   delta / share useful among each ranker's top 5.
2. How much of a "useful" label is noise? For 300 labelled questions, score Qwen with 10 passages drawn from other
   questions' candidates (unrelated to the question) and compare their deltas with the real candidates'.
Writes runs/diagnose.json.
"""
import hashlib,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src/scripts'))
from clinical_gateway.rag import load_snippets,option_probs,require_idle_gpu

ROOT=Path('rag');POS=.1;SEED=20260923

def auc(scores,labels):
    """Mann-Whitney AUC: chance that a random useful passage outscores a random non-useful one (ties count half)."""
    order=sorted(range(len(scores)),key=lambda i:scores[i]);ranks=[0.0]*len(scores);i=0
    while i<len(order):
        j=i
        while j+1<len(order) and scores[order[j+1]]==scores[order[i]]:j+=1
        for k in range(i,j+1):ranks[order[k]]=(i+j)/2+1
        i=j+1
    pos=sum(labels);neg=len(labels)-pos
    return (sum(r for r,l in zip(ranks,labels) if l)-pos*(pos+1)/2)/(pos*neg)

def main():
    require_idle_gpu()
    import os
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0');os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER','0')
    from rag_mirage_eval import laya_scores,medcpt_scores
    from rag_label import SYSTEM,user_message
    questions={r['id']:r for r in map(json.loads,open(ROOT/'runs/medqa_train_candidates.jsonl'))}
    labels=sorted(map(json.loads,open(ROOT/'runs/medqa_train_labels.jsonl')),key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
    validation=labels[:len(labels)//20];text=load_snippets(ROOT)  # the same held-out split rag_laya_data.py uses
    rows=[{'id':r['id'],'question':questions[r['id']]['question'],'snippets':[text[c['id']] for c in r['candidates']]} for r in validation]
    rankers={'laya':laya_scores(rows),'medcpt':medcpt_scores(rows),
             'bm25':{r['id']:[c['score'] for c in r['candidates']] for r in validation}}
    import torch;torch.cuda.empty_cache()
    report={'ranking_on_heldout_labels':{}}
    for name,s in rankers.items():
        flat=[(x,c['delta']) for r in validation for x,c in zip(s[r['id']],r['candidates'])]
        top=[c for r in validation for _,c in sorted(zip(s[r['id']],r['candidates']),key=lambda t:-t[0])[:5]]
        report['ranking_on_heldout_labels'][name]={'auc_useful':auc([x for x,_ in flat],[d>=POS for _,d in flat]),
            'auc_harmful':auc([-x for x,_ in flat],[d<=-POS for _,d in flat]),
            'top5_mean_delta':sum(c['delta'] for c in top)/len(top),'top5_useful_share':sum(c['delta']>=POS for c in top)/len(top)}
    allc=[c for r in validation for c in r['candidates']]
    report['ranking_on_heldout_labels']['all_50']={'mean_delta':sum(c['delta'] for c in allc)/len(allc),'useful_share':sum(c['delta']>=POS for c in allc)/len(allc)}
    rng=random.Random(SEED);sample=rng.sample(labels,300);pool=[(r['id'],c['id']) for r in labels for c in r['candidates']]
    jobs=[]
    for r in sample:
        for _ in range(10):
            qid,cid=rng.choice(pool)
            while qid==r['id']:qid,cid=rng.choice(pool)
            jobs.append((r,text[cid]))
    from vllm import LLM,SamplingParams
    llm=LLM(model=str(ROOT/'models/qwen'),gpu_memory_utilization=0.6,max_model_len=32768,seed=0,logprobs_mode='processed_logprobs')
    tok=llm.get_tokenizer();letter_ids={l:tok.encode(l,add_special_tokens=False)[0] for l in 'ABCD'}
    params=SamplingParams(temperature=0,max_tokens=1,logprobs=4,allowed_token_ids=list(letter_ids.values()))
    prompts=[tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':user_message(questions[r['id']],p)}],
                                     tokenize=False,add_generation_prompt=True) for r,p in jobs]
    unrelated=[option_probs(o.outputs[0].logprobs[0],letter_ids)[r['answer']]-r['p_base'] for (r,_),o in zip(jobs,llm.generate(prompts,params,use_tqdm=False))]
    real=[c['delta'] for r in sample for c in r['candidates']]
    share=lambda xs,f:sum(map(f,xs))/len(xs)
    report['noise_control']={'questions':len(sample),
        'unrelated_passages':{'n':len(unrelated),'mean_delta':sum(unrelated)/len(unrelated),'share_ge_0.1':share(unrelated,lambda d:d>=POS),'share_le_-0.1':share(unrelated,lambda d:d<=-POS)},
        'bm25_candidates':{'n':len(real),'mean_delta':sum(real)/len(real),'share_ge_0.1':share(real,lambda d:d>=POS),'share_le_-0.1':share(real,lambda d:d<=-POS)}}
    (ROOT/'runs/diagnose.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

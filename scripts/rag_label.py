"""Baseline pass, then usefulness labels: how much one retrieved passage changes Qwen2.5-3B's probability of the
correct MedQA answer.

1. Baseline: Qwen scores every training question without a passage (runs/medqa_train_baseline.jsonl).
2. Labels: questions Qwen already answers with probability >= RAG_SKIP (default 0.95) are skipped, since no passage
   can raise them much; every other question is scored once per candidate passage (from scripts/rag_candidates.py).
Scoring is a single forward pass: the next token is restricted to the option letters and their probabilities are
read directly, so no text is generated and Qwen cannot refuse. The question precedes the passage, so vLLM's prefix
cache reuses the shared part. Labels are appended per batch of questions, so a stopped run resumes.
Env: RAG_K candidates per question (default 50), RAG_SKIP (default 0.95).
"""
import json,os,time
from pathlib import Path
from clinical_gateway.rag import format_options,load_snippets,option_probs,require_idle_gpu

ROOT=Path('rag');BATCH=100
SYSTEM='You are a helpful medical expert. Answer the multiple-choice medical question with the letter of the correct option only.'

def user_message(row,passage=None):
    text=f'Here is the question:\n{row["question"]}\n\nHere are the potential choices:\n{format_options(row["options"])}'
    if passage:text+=f'\n\nHere is a document that may help:\n(Title: {passage["title"]}) {passage["content"]}'
    return text+'\n\nAnswer with the letter only.'

def summarise(baseline,labelled,skip):
    deltas=[c['delta'] for r in labelled for c in r['candidates']];best=[max(c['delta'] for c in r['candidates']) for r in labelled]
    frac=lambda xs,f:sum(map(f,xs))/len(xs)
    return {'questions':len(baseline),
            'baseline_accuracy':frac(baseline,lambda r:max(r['base_probs'],key=r['base_probs'].get)==r['answer']),
            'mean_p_base':frac(baseline,lambda r:r['p_base']),f'skipped_p_base_ge_{skip}':frac(baseline,lambda r:r['p_base']>=skip),
            'labelled_questions':len(labelled),'labelled_passages':len(deltas),
            'questions_with_helpful_passage':{t:frac(best,lambda b:b>=t) for t in (.05,.1,.2,.3)},
            'passages_helpful_ge_0.1':frac(deltas,lambda d:d>=.1),'passages_harmful_le_-0.1':frac(deltas,lambda d:d<=-.1),
            'mean_delta':sum(deltas)/len(deltas)}

def main():
    require_idle_gpu()
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER','0')
    from vllm import LLM,SamplingParams
    k=int(os.environ.get('RAG_K',50));skip=float(os.environ.get('RAG_SKIP',.95))
    rows=[json.loads(l) for l in open(ROOT/'runs/medqa_train_candidates.jsonl')]
    llm=LLM(model=str(ROOT/'models/qwen'),gpu_memory_utilization=0.6,max_model_len=32768,seed=0,logprobs_mode='processed_logprobs')
    tok=llm.get_tokenizer()
    letter_ids={l:tok.encode(l,add_special_tokens=False) for l in 'ABCD'}
    assert all(len(v)==1 for v in letter_ids.values()),letter_ids
    letter_ids={l:v[0] for l,v in letter_ids.items()}
    params=SamplingParams(temperature=0,max_tokens=1,logprobs=len(letter_ids),allowed_token_ids=list(letter_ids.values()))
    def score(jobs):
        prompts=[tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':user_message(r,p)}],
                                         tokenize=False,add_generation_prompt=True) for r,p in jobs]
        return [option_probs(o.outputs[0].logprobs[0],letter_ids) for o in llm.generate(prompts,params,use_tqdm=False)]
    start=time.time()
    base_path=ROOT/'runs/medqa_train_baseline.jsonl'
    if not base_path.exists():
        probs=score([(r,None) for r in rows])
        base_path.write_text(''.join(json.dumps({'id':r['id'],'answer':r['answer'],'base_probs':p,'p_base':p[r['answer']]})+'\n' for r,p in zip(rows,probs)))
        print(f'baseline: {len(rows)} questions, {time.time()-start:.0f}s',flush=True)
    baseline={b['id']:b for b in map(json.loads,open(base_path))}
    out=ROOT/'runs/medqa_train_labels.jsonl'
    done={json.loads(l)['id'] for l in open(out)} if out.exists() else set()
    todo=[r for r in rows if baseline[r['id']]['p_base']<skip and r['id'] not in done];text=load_snippets(ROOT)
    for i in range(0,len(todo),BATCH):
        batch=todo[i:i+BATCH];jobs=[(r,c) for r in batch for c in r['candidates'][:k]]
        probs=iter(score([(r,text[c['id']]) for r,c in jobs]))
        with open(out,'a') as f:
            for r in batch:
                p0=baseline[r['id']]['p_base'];cands=[]
                for c in r['candidates'][:k]:p=next(probs)[r['answer']];cands.append({**c,'p':p,'delta':p-p0})
                f.write(json.dumps({'id':r['id'],'answer':r['answer'],'p_base':p0,'candidates':cands})+'\n')
        print(f'labels: {min(i+BATCH,len(todo))}/{len(todo)} questions, {time.time()-start:.0f}s',flush=True)
    summary={**summarise(list(baseline.values()),[json.loads(l) for l in open(out)],skip),'k':k,'seconds_this_run':round(time.time()-start,1)}
    (ROOT/'runs/medqa_train_labels_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

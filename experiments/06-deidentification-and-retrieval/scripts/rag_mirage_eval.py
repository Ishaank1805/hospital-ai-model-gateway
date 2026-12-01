"""Final evaluation on all of MIRAGE: does fine-tuned Laya's passage selection help Qwen2.5-3B more than plain BM25?

Every condition starts from the same MedRAG BM25 top 50 (scripts/rag_bm25.py with RAG_N=0, RAG_K=50) and uses
MedRAG's prompts; a condition that selects no passage falls back to MedRAG's no-retrieval CoT prompt.
  cot           no retrieval
  bm25_k5/k32   BM25's top 5 / top 32 (k=32 is MedRAG's setting)
  medcpt_k5     top 5 after MedCPT's cross-encoder reranks the 50 (the standard medical reranker)
  laya_k5       top 5 by fine-tuned Laya's P(useful)
  laya_select   passages with P(useful) >= 0.5, best first, at most 5, possibly none
Laya and MedCPT scores are cached per model in runs/mirage_{laya,medcpt}_scores.json, so a rerun only regenerates answers.
"""
import json,os,sys,time
from collections import defaultdict
from pathlib import Path
from clinical_gateway.rag import format_context,format_options,laya_passage,parse_choice,require_idle_gpu

ROOT=Path('rag');CONTEXT_TOKENS=28000;THRESHOLD=.5;MAX_SELECT=5
LAYA=ROOT/'checkpoints/laya_rag_usefulness';MEDCPT=ROOT/'models/medcpt_ce'

def laya_scores(rows):
    """Fine-tuned Laya's P(useful) per passage. Its checkpoint config keeps the 1,024-token training context; longer
    pairs are truncated."""
    import laya
    from layaft.task import Task
    question={'useful':Task.load('src/tasks/rag_usefulness.yaml').laya['useful']}
    agent=laya.load(str(LAYA),device='cuda')
    return {r['id']:[x['answers']['useful']['noul'] for x in agent.predict_batch(
        [{'question':r['question'],'passage':laya_passage(s)} for s in r['snippets']],question,batch_size=len(r['snippets']))] if r['snippets'] else []
        for r in rows}

def medcpt_scores(rows):
    """MedCPT cross-encoder logits per passage, as in its model card (query, title + text), max 512 tokens."""
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MEDCPT);model=AutoModelForSequenceClassification.from_pretrained(MEDCPT).half().cuda().eval()
    scores={}
    with torch.no_grad():
        for r in rows:
            if not r['snippets']:scores[r['id']]=[];continue
            enc=tok([r['question']]*len(r['snippets']),[f'{s["title"]}. {s["content"]}' for s in r['snippets']],
                    truncation=True,padding=True,max_length=512,return_tensors='pt').to('cuda')
            scores[r['id']]=model(**enc).logits.squeeze(1).float().tolist()
    return scores

def cached(path,compute,rows):
    """Score once and keep it: each reranker's scores survive a later failure."""
    if not path.exists():
        import torch
        scores=compute(rows);torch.cuda.empty_cache()
        path.write_text(json.dumps(scores))
    return json.loads(path.read_text())

def main():
    require_idle_gpu()
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER','0')
    rows=[json.loads(l) for l in open(ROOT/'runs/mirage_all_bm25.jsonl')]
    scores={'laya':cached(ROOT/'runs/mirage_laya_scores.json',laya_scores,rows),'medcpt':cached(ROOT/'runs/mirage_medcpt_scores.json',medcpt_scores,rows)}
    def top(r,key,k):
        order=sorted(range(len(r['snippets'])),key=lambda i:-scores[key][r['id']][i])[:k]
        return [(r['snippets'][i],scores[key][r['id']][i]) for i in order]
    selectors={'cot':lambda r:[],'bm25_k5':lambda r:r['snippets'][:5],'bm25_k32':lambda r:r['snippets'][:32],
               'medcpt_k5':lambda r:[s for s,_ in top(r,'medcpt',5)],'laya_k5':lambda r:[s for s,_ in top(r,'laya',5)],
               'laya_select':lambda r:[s for s,p in top(r,'laya',MAX_SELECT) if p>=THRESHOLD]}
    from vllm import LLM,SamplingParams
    sys.path.insert(0,str(ROOT/'third_party'));import medrag_template as T
    llm=LLM(model=str(ROOT/'models/qwen'),gpu_memory_utilization=0.6,max_model_len=32768,seed=0)
    tok=llm.get_tokenizer();params=SamplingParams(temperature=0,max_tokens=1024)
    def messages(r,snips):
        options=format_options(r['options'])
        if not snips:return [{'role':'system','content':T.general_cot_system},{'role':'user','content':T.general_cot.render(question=r['question'],options=options)}]
        context=tok.decode(tok.encode(format_context(snips),add_special_tokens=False)[:CONTEXT_TOKENS])
        return [{'role':'system','content':T.general_medrag_system},{'role':'user','content':T.general_medrag.render(context=context,question=r['question'],options=options)}]
    report={'n':len(rows),'threshold':THRESHOLD,'conditions':{}};preds=[]
    for name,select in selectors.items():
        chosen=[select(r) for r in rows];start=time.time()
        outs=llm.chat([messages(r,c) for r,c in zip(rows,chosen)],params,use_tqdm=False);elapsed=time.time()-start
        tasks=defaultdict(lambda:{'n':0,'correct':0,'unparsed':0})
        for r,c,o in zip(rows,chosen,outs):
            choice=parse_choice(o.outputs[0].text);t=tasks[r['task']]
            t['n']+=1;t['correct']+=choice==r['answer'];t['unparsed']+=choice is None
            preds.append({'id':r['id'],'condition':name,'passages':[s['id'] for s in c],'choice':choice,'answer':r['answer'],
                          'prompt_tokens':len(o.prompt_token_ids),'output':o.outputs[0].text})
        for t in tasks.values():t['accuracy']=t['correct']/t['n']
        mine=[p for p in preds if p['condition']==name]
        report['conditions'][name]={'seconds':round(elapsed,1),'tasks':dict(tasks),'average':sum(t['accuracy'] for t in tasks.values())/len(tasks),
            'mean_prompt_tokens':sum(p['prompt_tokens'] for p in mine)/len(mine),'mean_passages':sum(len(p['passages']) for p in mine)/len(mine),
            'no_passage_rate':sum(not p['passages'] for p in mine)/len(mine)}
        print(name,json.dumps(report['conditions'][name]),flush=True)
    (ROOT/'runs/mirage_eval_predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in preds))
    (ROOT/'runs/mirage_eval.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

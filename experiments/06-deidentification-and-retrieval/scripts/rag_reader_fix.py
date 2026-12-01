"""Is Qwen's retrieval penalty on MIRAGE a prompt/format artifact? Reruns MedRAG-style conditions with two fixes:
a prompt that lets the reader ignore unhelpful documents but always pick an option, and output constrained to
{"step_by_step_thinking": str, "answer_choice": one of the question's option letters} by vLLM structured outputs.

All conditions reuse the BM25 top 50 in runs/mirage_all_bm25.jsonl and the cached MedCPT scores.
  cot_orig, bm25_k5_orig   MedRAG's own CoT / RAG prompts, free output (same-run reproduction of the penalty)
  cot_fix, bm25_k5_fix     one repaired prompt, constrained output; only the document block differs
  shuf_k5_fix              repaired prompt with a donor question's BM25 top 5 (shuffled-passage control)
  bm25_k32_fix, medcpt_k5_fix   secondary retrieval settings, repaired prompt
  cot_con, bm25_k5_con     MedRAG's prompts with constrained output (separates the constraint from the wording)
  top50gold_k5_fix, top50wrong_k5_fix   BM25 top 50 reranked toward the gold / a fixed wrong option's text (headroom screen)
  qopts_k5_fix, oracle_k5_fix, antioracle_k5_fix   repaired prompt with BM25 top 5 for question+options /
                           question stem+gold option / question stem+wrong option queries
                           (only when rag_query_variants.py has written their lists; oracle is an upper bound)
Env: CONDS (comma list, default all), MODEL (default rag/models/qwen), TAG (output name prefix, default q3b),
ORDER_SEED (shuffle generation order; appended to the output name), GPU_UTIL, TEXT_ONLY (set for Qwen3.5)
and LIMIT (smoke test on an evenly spaced subset; use a separate TAG).
Each condition writes runs/rf/<TAG>_<cond>[_s<seed>].jsonl, so a stopped run resumes at the next condition.
"""
import hashlib,json,os,random,re,sys,time
from pathlib import Path
from clinical_gateway.rag import format_context,format_options,parse_choice,require_idle_gpu

ROOT=Path('rag');OUT=ROOT/'runs/rf';CONTEXT_TOKENS=28000;SEED=20261025

FIX_SYSTEM='''You are a helpful medical expert, and your task is to answer a multi-choice medical question. Documents retrieved from medical textbooks may be provided. If provided, they may or may not be relevant: use them only if they help, and otherwise answer from your own medical knowledge. Never conclude that the answer is not in the documents; you must always choose exactly one of the provided options. Please first think step-by-step and then choose the answer from the provided options. Organize your output in a json formatted as Dict{"step_by_step_thinking": Str(explanation), "answer_choice": Str{A/B/C/...}}. Your responses will be used for research purposes only, so please have a definite answer.'''

def fix_user(context,question,options):
    """MedRAG's user template with the document block made optional, so the matched pair differs only in documents."""
    docs=f'Here are the documents:\n{context}\n\n' if context is not None else ''
    return f'{docs}Here is the question:\n{question}\n\nHere are the potential choices:\n{options}\n\nPlease think step-by-step and generate your output in json:'

def schema(options):
    return {'type':'object','properties':{'step_by_step_thinking':{'type':'string'},'answer_choice':{'type':'string','enum':sorted(options)}},
            'required':['step_by_step_thinking','answer_choice'],'additionalProperties':False}

def donors(rows):
    """Fixed donor per question for the shuffled control: another question of the same task, sharing no passage
    with the recipient's top 50, so passage style and length stay comparable."""
    rng=random.Random(SEED);by_task={};out={}
    for r in rows:by_task.setdefault(r['task'],[]).append(r)
    for group in by_task.values():
        for r in group:
            own={s['id'] for s in r['snippets']}
            while True:
                d=group[rng.randrange(len(group))]
                if d['id']!=r['id'] and len(d['snippets'])>=5 and not own&{s['id'] for s in d['snippets'][:5]}:break
            out[r['id']]=d['snippets'][:5]
    return out

def wrong(r):
    """Fixed random wrong option; same choice as rag_query_variants.wrong (the anti-oracle)."""
    keys=sorted(k for k in r['options'] if k!=r['answer'])
    return keys[int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%len(keys)]

def target_rerank(r,target,medcpt,k=5):
    """Answer-informed rerank of the question's own BM25 top 50 (a screen for headroom, not a method): passages naming
    the target option and no other option first, then any naming it, then the rest; ties by MedCPT, then BM25 order."""
    def names(text,key):
        t=r['options'][key].strip().lower()
        return bool(t) and re.search(rf'(?<!\w){re.escape(t)}(?!\w)',text) is not None
    def tier(s):
        text=(s['title']+' '+s['content']).lower()
        if not names(text,target):return 2
        return 1 if any(names(text,o) for o in r['options'] if o!=target) else 0
    order=sorted(range(len(r['snippets'])),key=lambda i:(tier(r['snippets'][i]),-medcpt[r['id']][i],i))
    return [r['snippets'][i] for i in order[:k]]

def main():
    require_idle_gpu()
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0');os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER','0')
    rows=[json.loads(l) for l in open(ROOT/'runs/mirage_all_bm25.jsonl')]
    if os.environ.get('LIMIT'):rows=rows[::len(rows)//int(os.environ['LIMIT'])][:int(os.environ['LIMIT'])]  # smoke test: spread over all tasks
    medcpt=json.loads((ROOT/'runs/mirage_medcpt_scores.json').read_text());shuf=donors(rows)
    def by_medcpt(r,k):return [r['snippets'][i] for i in sorted(range(len(r['snippets'])),key=lambda i:-medcpt[r['id']][i])[:k]]
    sys.path.insert(0,str(ROOT/'third_party'));import medrag_template as T
    none=lambda r:None;k5=lambda r:r['snippets'][:5]
    # name: (prompt style, passages, constrained)
    conds={'cot_orig':('orig',none,False),'bm25_k5_orig':('orig',k5,False),'cot_fix':('fix',none,True),'bm25_k5_fix':('fix',k5,True),
           'shuf_k5_fix':('fix',lambda r:shuf[r['id']],True),'bm25_k32_fix':('fix',lambda r:r['snippets'][:32],True),
           'medcpt_k5_fix':('fix',lambda r:by_medcpt(r,5),True),'cot_con':('orig',none,True),'bm25_k5_con':('orig',k5,True),
           'top50gold_k5_fix':('fix',lambda r:target_rerank(r,r['answer'],medcpt),True),'top50wrong_k5_fix':('fix',lambda r:target_rerank(r,wrong(r),medcpt),True)}
    variant=lambda n:{x['id']:x['snippets'] for x in map(json.loads,open(ROOT/f'runs/mirage_bm25_{n}.jsonl'))}  # from rag_query_variants.py
    for n in ('qopts','oracle','antioracle'):
        if (ROOT/f'runs/mirage_bm25_{n}.jsonl').exists():conds[f'{n}_k5_fix']=('fix',(lambda v:lambda r:v[r['id']])(variant(n)),True)
    tag=os.environ.get('TAG','q3b');seed=os.environ.get('ORDER_SEED');suffix=f'_s{seed}' if seed else ''
    todo=[c for c in os.environ.get('CONDS',','.join(conds)).split(',') if not (OUT/f'{tag}_{c}{suffix}.jsonl').exists()]
    if not todo:return
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    text_only={'limit_mm_per_prompt':{'image':0,'video':0}} if os.environ.get('TEXT_ONLY') else {}  # Qwen3.5 is multimodal; skip its vision encoder
    llm=LLM(model=os.environ.get('MODEL',str(ROOT/'models/qwen')),gpu_memory_utilization=float(os.environ.get('GPU_UTIL',.85)),max_model_len=32768,seed=0,**text_only)
    tok=llm.get_tokenizer();OUT.mkdir(parents=True,exist_ok=True)
    order=list(range(len(rows)))
    if seed:random.Random(int(seed)).shuffle(order)
    def messages(style,r,snips):
        options=format_options(r['options'])
        context=None if not snips else tok.decode(tok.encode(format_context(snips),add_special_tokens=False)[:CONTEXT_TOKENS])
        if style=='fix':return [{'role':'system','content':FIX_SYSTEM},{'role':'user','content':fix_user(context,r['question'],options)}]
        if context is None:return [{'role':'system','content':T.general_cot_system},{'role':'user','content':T.general_cot.render(question=r['question'],options=options)}]
        return [{'role':'system','content':T.general_medrag_system},{'role':'user','content':T.general_medrag.render(context=context,question=r['question'],options=options)}]
    for name in todo:
        style,passages,constrained=conds[name];start=time.time()
        msgs=[messages(style,rows[i],passages(rows[i])) for i in order]
        params=[SamplingParams(temperature=0,max_tokens=4096,structured_outputs=StructuredOutputsParams(json=schema(rows[i]['options'])) if constrained else None) for i in order]
        outs=llm.chat(msgs,params,use_tqdm=False,chat_template_kwargs={'enable_thinking':False})  # Qwen3.5 thinks by default; Qwen2.5 ignores it
        path=OUT/f'{tag}_{name}{suffix}.jsonl';part=path.with_name(path.name+'.part')
        with open(part,'w') as f:
            for i,o in zip(order,outs):
                r=rows[i];g=o.outputs[0];choice=parse_choice(g.text)
                f.write(json.dumps({'id':r['id'],'task':r['task'],'choice':choice,'answer':r['answer'],'finish':g.finish_reason,
                                    'prompt_tokens':len(o.prompt_token_ids),'output':g.text})+'\n')
        part.rename(path)
        print(name+suffix,f'{time.time()-start:.0f}s',flush=True)
if __name__=='__main__':main()

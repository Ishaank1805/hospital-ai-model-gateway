"""Sanity-check the MedRAG setup with Qwen2.5-3B: CoT without retrieval vs MedRAG (BM25 MedText, k=32) on a MIRAGE sample.

Prompts are MedRAG's own templates. Retrieval output comes from scripts/rag_bm25.py. Refuses to start if someone
else is using the GPU, and only claims part of its memory.
"""
import json,os,sys,time
from collections import defaultdict
from pathlib import Path
from clinical_gateway.rag import format_context,format_options,parse_choice

ROOT=Path('rag');CONTEXT_TOKENS=28000  # MedRAG truncates context to ~30k tokens for 32k-context models

def main():
    import torch
    free,total=torch.cuda.mem_get_info()
    if total-free>2<<30:raise SystemExit(f'GPU busy ({(total-free)>>20} MiB used by others); not starting')
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER','0')  # its JIT build needs a newer nvcc than the host's; decoding is greedy anyway
    from vllm import LLM,SamplingParams
    sys.path.insert(0,str(ROOT/'third_party'));import medrag_template as T
    rows=[json.loads(l) for l in open(ROOT/'runs/mirage_sample_bm25.jsonl')]
    llm=LLM(model=str(ROOT/'models/qwen'),gpu_memory_utilization=0.6,max_model_len=32768,seed=0)
    tok=llm.get_tokenizer();params=SamplingParams(temperature=0,max_tokens=1024)
    def context(snips):return tok.decode(tok.encode(format_context(snips),add_special_tokens=False)[:CONTEXT_TOKENS])
    conditions={
        'cot':lambda r:[{'role':'system','content':T.general_cot_system},
                        {'role':'user','content':T.general_cot.render(question=r['question'],options=format_options(r['options']))}],
        'medrag_bm25_k32':lambda r:[{'role':'system','content':T.general_medrag_system},
                        {'role':'user','content':T.general_medrag.render(context=context(r['snippets']),question=r['question'],options=format_options(r['options']))}]}
    report={'n':len(rows),'conditions':{}};preds=[]
    for name,build in conditions.items():
        start=time.time();outs=llm.chat([build(r) for r in rows],params,use_tqdm=False);elapsed=time.time()-start
        tasks=defaultdict(lambda:{'n':0,'correct':0,'unparsed':0,'truncated':0})
        for r,o in zip(rows,outs):
            g=o.outputs[0];choice=parse_choice(g.text);t=tasks[r['task']]
            t['n']+=1;t['correct']+=choice==r['answer'];t['unparsed']+=choice is None;t['truncated']+=g.finish_reason=='length'
            preds.append({'id':r['id'],'condition':name,'choice':choice,'answer':r['answer'],'prompt_tokens':len(o.prompt_token_ids),'output':g.text})
        for t in tasks.values():t['accuracy']=t['correct']/t['n']
        report['conditions'][name]={'seconds':round(elapsed,1),'tasks':dict(tasks),
            'average':sum(t['accuracy'] for t in tasks.values())/len(tasks),
            'mean_prompt_tokens':sum(p['prompt_tokens'] for p in preds if p['condition']==name)/len(rows)}
    (ROOT/'runs/mirage_check_predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in preds))
    (ROOT/'runs/mirage_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

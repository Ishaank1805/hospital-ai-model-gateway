"""Retrieve usefulness-label candidates: MedRAG BM25 top-k over MedText for every MedQA training question.

Questions are written in SHA-256 order of their id, so any prefix (e.g. a 200-question trial) is a fixed sample.
Training questions whose text appears in MIRAGE are dropped. Only snippet ids are stored; text comes from the
chunks. Env: RAG_K candidates per question (default 50).
"""
import hashlib,json,os
from pathlib import Path
from clinical_gateway.rag import MedTextBM25

ROOT=Path('rag')

def main():
    k=int(os.environ.get('RAG_K',50))
    mirage={q['question'].strip() for task in json.loads((ROOT/'datasets/mirage/benchmark.json').read_text()).values() for q in task.values()}
    rows=[{'id':f'medqa-train-{i}',**json.loads(line)} for i,line in enumerate(open(ROOT/'datasets/medqa/phrases_no_exclude_train.jsonl'))]
    kept=[r for r in rows if r['question'].strip() not in mirage]
    kept.sort(key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
    bm25=MedTextBM25(ROOT);out=ROOT/'runs/medqa_train_candidates.jsonl';out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w') as f:
        for r in kept:
            f.write(json.dumps({'id':r['id'],'question':r['question'],'options':r['options'],'answer':r['answer_idx'],
                                'candidates':bm25.search(r['question'],k)})+'\n')
    print(f'{len(kept)} of {len(rows)} MedQA train questions ({len(rows)-len(kept)} overlap MIRAGE), k={k} -> {out}')
if __name__=='__main__':main()

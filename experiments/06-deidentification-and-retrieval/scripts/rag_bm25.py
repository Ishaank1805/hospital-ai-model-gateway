"""MedRAG BM25 (clinical_gateway.rag.MedTextBM25) for MIRAGE questions; writes top-k snippets per question.

Retrieval uses the question only, without options, as in MIRAGE. Env: RAG_N questions per MIRAGE task (default 100; 0 = all of
MIRAGE, written to runs/mirage_all_bm25.jsonl), RAG_K (default 32).
"""
import json,os
from pathlib import Path
from clinical_gateway.rag import MedTextBM25,load_snippets,mirage_sample

ROOT=Path('rag')

def main():
    k=int(os.environ.get('RAG_K',32));n=int(os.environ.get('RAG_N',100))
    bm25=MedTextBM25(ROOT);text=load_snippets(ROOT)
    bench=json.loads((ROOT/'datasets/mirage/benchmark.json').read_text())
    questions=mirage_sample(bench,n or max(map(len,bench.values())))
    out=ROOT/('runs/mirage_sample_bm25.jsonl' if n else 'runs/mirage_all_bm25.jsonl');out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w') as f:
        for q in questions:
            f.write(json.dumps({**q,'snippets':[{**text[h['id']],**h} for h in bm25.search(q['question'],k)]})+'\n')
    print(f'{len(questions)} questions, k={k} -> {out}')
if __name__=='__main__':main()

"""BM25 top 5 for MIRAGE with richer queries, to test whether better retrieval could help the reader at all.
  qopts    question + all option texts (a legitimate query; MedRAG uses the question alone)
  oracle   the question's last sentence (the actual ask) + the gold option's text (cheats: an optimistic upper bound
           on retrieval quality; the whole vignette would drown the few answer words in BM25)
  antioracle  the same with a fixed random wrong option: if the reader just follows whichever option the passages
           mention, this loses about what oracle gains
Same MedText BM25 index as runs/mirage_all_bm25.jsonl. Writes runs/mirage_bm25_<variant>.jsonl
({id, snippets}); the reader conditions qopts_k5_fix / oracle_k5_fix in rag_reader_fix.py read them.
Usage (JAVA_HOME set, run where rag/corpus has the indexes): rag_query_variants.py [limit [variant,...]]
"""
import hashlib,json,re,sys
from pathlib import Path
from clinical_gateway.rag import MedTextBM25,load_snippets

ROOT=Path('rag');K=5

def stem(question):
    """Last sentence of a vignette, e.g. 'Which of the following is the most likely diagnosis?'"""
    parts=[p for p in re.split(r'(?<=[.?!])\s+',question.strip()) if p]
    return parts[-1] if parts else question

def wrong(r):
    keys=sorted(k for k in r['options'] if k!=r['answer'])
    return keys[int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%len(keys)]

def main():
    rows=[json.loads(l) for l in open(ROOT/'runs/mirage_all_bm25.jsonl')]
    if len(sys.argv)>1 and int(sys.argv[1]):rows=rows[:int(sys.argv[1])]
    bm25=MedTextBM25(ROOT);text=load_snippets(ROOT)
    # Self-check: the question-only query must reproduce the stored ranking.
    for r in rows[:20]:
        assert [h['id'] for h in bm25.search(r['question'],K)]==[s['id'] for s in r['snippets'][:K]],r['id']
    queries={'qopts':lambda r:r['question']+'\n'+'\n'.join(r['options'][k] for k in sorted(r['options'])),
             'oracle':lambda r:stem(r['question'])+'\n'+r['options'][r['answer']],
             'antioracle':lambda r:stem(r['question'])+'\n'+r['options'][wrong(r)]}
    if len(sys.argv)>2:queries={k:queries[k] for k in sys.argv[2].split(',')}
    for name,query in queries.items():
        with open(ROOT/f'runs/mirage_bm25_{name}.jsonl','w') as f:
            for r in rows:
                f.write(json.dumps({'id':r['id'],'snippets':[{**text[h['id']],'score':h['score']} for h in bm25.search(query(r),K)]})+'\n')
        print(name,'done',flush=True)
if __name__=='__main__':main()

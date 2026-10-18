"""MedRAG BM25 over Textbooks + StatPearls ("MedText"); writes top-k snippets per MIRAGE sample question.

Uses the Anserini 0.22.1 jar shipped in pyserini 0.22.1 (the version MedRAG pins) through pyjnius, exactly as
pyserini's LuceneSearcher and `python -m pyserini.index.lucene` do, without pyserini's dense-retrieval imports
(faiss, torch). Same indexing arguments as MedRAG's Retriever; SimpleSearcher defaults to BM25 k1=0.9, b=0.4.
Each corpus is searched separately and pooled by score (MedRAG's merge for one retriever). Retrieval uses the
question only, without options, as in MIRAGE. Env: RAG_N questions per MIRAGE task (default 100), RAG_K (default 32).
"""
import importlib.util,json,os
from pathlib import Path
from clinical_gateway.rag import merge_hits,mirage_sample

ROOT=Path('rag');CORPORA=('textbooks','statpearls')

def anserini():
    import jnius_config
    jnius_config.add_classpath(str(next(Path(importlib.util.find_spec('pyserini').submodule_search_locations[0]).glob('resources/jars/anserini-*-fatjar.jar'))))
    from jnius import autoclass
    return autoclass('io.anserini.index.IndexCollection'),autoclass('io.anserini.search.SimpleSearcher')

def searcher(corpus,index_collection,simple_searcher):
    index=ROOT/'corpus'/corpus/'index/bm25'
    if not index.exists():
        index_collection.main(['-collection','JsonCollection','-input',str(ROOT/'corpus'/corpus/'chunk'),'-index',str(index),
                               '-generator','DefaultLuceneDocumentGenerator','-threads','8'])
    return simple_searcher(str(index))

def snippets(corpus):
    rows={}
    for path in (ROOT/'corpus'/corpus/'chunk').glob('*.jsonl'):
        for line in open(path):
            if line.strip():r=json.loads(line);rows[r['id']]={'id':r['id'],'title':r['title'],'content':r['content']}
    return rows

def main():
    k=int(os.environ.get('RAG_K',32));n=int(os.environ.get('RAG_N',100))
    jindex,jsearch=anserini()
    searchers={c:searcher(c,jindex,jsearch) for c in CORPORA};text={c:snippets(c) for c in CORPORA}
    questions=mirage_sample(json.loads((ROOT/'datasets/mirage/benchmark.json').read_text()),n)
    out=ROOT/'runs/mirage_sample_bm25.jsonl';out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w') as f:
        for q in questions:
            hits=[[{**text[c][h.docid],'corpus':c,'score':h.score} for h in searchers[c].search(q['question'],k)] for c in CORPORA]
            f.write(json.dumps({**q,'snippets':merge_hits(hits,k)})+'\n')
    print(f'{len(questions)} questions, k={k} -> {out}')
if __name__=='__main__':main()

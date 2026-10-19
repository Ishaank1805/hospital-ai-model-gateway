"""MedRAG-compatible retrieval merging, prompt formatting and answer parsing (Xiong et al. 2024, commit 7599a72)."""
import hashlib,importlib.util,json,math,re
from pathlib import Path

CORPORA=('textbooks','statpearls')  # MedRAG's "MedText"

class MedTextBM25:
    """MedRAG's BM25 over MedText via the Anserini 0.22.1 jar shipped in MedRAG's pinned pyserini 0.22.1.

    Called through pyjnius exactly as pyserini's LuceneSearcher and `python -m pyserini.index.lucene` do, without
    pyserini's dense-retrieval imports (faiss, torch). Indexing arguments match MedRAG's Retriever; SimpleSearcher
    defaults to BM25 k1=0.9, b=0.4. Each corpus is searched separately and pooled by score.
    """
    def __init__(self,root):
        import jnius_config
        jar=next(Path(importlib.util.find_spec('pyserini').submodule_search_locations[0]).glob('resources/jars/anserini-*-fatjar.jar'))
        jnius_config.add_classpath(str(jar))
        from jnius import autoclass
        index_collection,simple_searcher=autoclass('io.anserini.index.IndexCollection'),autoclass('io.anserini.search.SimpleSearcher')
        self.searchers={}
        for corpus in CORPORA:
            index=Path(root)/'corpus'/corpus/'index/bm25'
            if not index.exists():
                index_collection.main(['-collection','JsonCollection','-input',str(Path(root)/'corpus'/corpus/'chunk'),'-index',str(index),
                                       '-generator','DefaultLuceneDocumentGenerator','-threads','8'])
            self.searchers[corpus]=simple_searcher(str(index))

    def search(self,query,k):
        return merge_hits([[{'id':h.docid,'corpus':c,'score':h.score} for h in s.search(query,k)] for c,s in self.searchers.items()],k)

def load_snippets(root):
    rows={}
    for corpus in CORPORA:
        for path in (Path(root)/'corpus'/corpus/'chunk').glob('*.jsonl'):
            for line in open(path):
                if line.strip():r=json.loads(line);rows[r['id']]={'id':r['id'],'title':r['title'],'content':r['content']}
    return rows

def require_idle_gpu(max_used=2<<30):
    """The GPU host is shared: refuse to start if someone else is already using its memory."""
    import torch
    free,total=torch.cuda.mem_get_info()
    if total-free>max_used:raise SystemExit(f'GPU busy ({(total-free)>>20} MiB used by others); not starting')

def option_probs(logprobs,letter_ids):
    """Probabilities over the option letters from one restricted next-token step, renormalised over the letters."""
    p={letter:math.exp(logprobs[token].logprob) for letter,token in letter_ids.items()}
    total=sum(p.values())
    return {letter:v/total for letter,v in p.items()}

def merge_hits(hits_per_corpus,k):
    """Pool per-corpus BM25 hits and keep the k best scores, as MedRAG's RetrievalSystem.merge does for one retriever."""
    return sorted((h for hits in hits_per_corpus for h in hits),key=lambda h:-h['score'])[:k]

def laya_passage(snippet):
    return f'(Title: {snippet["title"]}) {snippet["content"]}'

def format_options(options):
    return '\n'.join(f'{key}. {options[key]}' for key in sorted(options))

def format_context(snippets):
    return '\n'.join(f'Document [{i}] (Title: {s["title"]}) {s["content"]}' for i,s in enumerate(snippets))

def parse_choice(text):
    """Read answer_choice from MedRAG's requested JSON; small models often emit invalid JSON, so match the key directly."""
    match=(re.search(r'"answer_choice"\s*:\s*(?:Str\()?"?\s*([A-Z])\b',text)  # Qwen sometimes copies the schema's Str(...)
           or re.search(r'\bAnswer:\s*([A-Z])\b',text))
    return match.group(1) if match else None

def mirage_sample(benchmark,per_task):
    """Deterministic per-task sample of MIRAGE (benchmark.json layout: {task: {qid: question}})."""
    rows=[]
    for task,questions in benchmark.items():
        ids=sorted(questions,key=lambda q:hashlib.sha256(f'{task}/{q}'.encode()).hexdigest())[:per_task]
        rows+=[{'id':f'{task}/{q}','task':task,**questions[q]} for q in ids]
    return rows

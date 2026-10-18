"""MedRAG-compatible retrieval merging, prompt formatting and answer parsing (Xiong et al. 2024, commit 7599a72)."""
import hashlib,re

def merge_hits(hits_per_corpus,k):
    """Pool per-corpus BM25 hits and keep the k best scores, as MedRAG's RetrievalSystem.merge does for one retriever."""
    return sorted((h for hits in hits_per_corpus for h in hits),key=lambda h:-h['score'])[:k]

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

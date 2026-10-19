"""Pinned upstream MedRAG candidates versus original Laya; retrieval-only."""
import argparse
import gc
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

from clinical_gateway.reporting import read_jsonl, write_report
from clinical_gateway.retrieval_laya import LayaReranker, rerank
from clinical_gateway.retrieval_metrics import article_metrics, paired_bootstrap
from clinical_gateway.retrieval_state import QueryStore


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def upstream_retriever(preparation, articles):
    import faiss
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU allocation required')
    source = Path('third_party/MedRAG/src/utils.py')
    spec = importlib.util.spec_from_file_location('pinned_medrag_utils', source)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    root = Path('.cache/retrieval/medrag_corpus')
    chunk_dir = root / 'bioasq_pilot/chunk'; chunk_dir.mkdir(parents=True, exist_ok=True)
    corpus_sha = preparation['prepared_sha256']['corpus.jsonl']
    article_path = preparation['models']['ncbi/MedCPT-Article-Encoder']['path']
    query_path = preparation['models']['ncbi/MedCPT-Query-Encoder']['path']
    index_dir = root / 'bioasq_pilot/index' / article_path
    identity = {'corpus_sha256': corpus_sha, 'medrag_revision': preparation['medrag_revision'],
                'article_model': preparation['models']['ncbi/MedCPT-Article-Encoder'],
                'source_sha256': sha(source), 'method': 'upstream CLS vectors; unnormalized exact inner product'}
    marker = index_dir / 'identity.json'
    started = time.perf_counter()
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError('index identity mismatch; use a new cache directory')
    else:
        index_dir.mkdir(parents=True, exist_ok=True)
        (chunk_dir / 'articles.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in articles))
        # Direct upstream indexing calls, with pinned local encoder paths.
        dimension = module.embed(str(chunk_dir), str(index_dir), article_path,
                                 batch_size=16, show_progress_bar=True)
        index = module.construct_index(str(index_dir), article_path, h_dim=dimension, HNSW=False)
        if index.ntotal != len(articles):
            raise ValueError('index contains wrong article count')
        write_report(marker, identity)
    retriever = module.Retriever(retriever_name=query_path, corpus_name='bioasq_pilot', db_dir=str(root))
    if retriever.index.ntotal != len(articles):
        raise ValueError('loaded index article count mismatch')
    if not str(retriever.embedding_function.device).startswith('cuda'):
        raise RuntimeError('MedCPT unexpectedly loaded on CPU')
    # id_only avoids upstream rereading the entire JSONL once for every hit.
    def retrieve(question, k):
        hits, scores = retriever.get_relevant_documents(question, k=k, id_only=True, show_progress_bar=False)
        result = []
        for hit, score in zip(hits, scores):
            source_name, number = hit['id'].rsplit('_', 1)
            if source_name != 'articles':
                raise ValueError('unexpected upstream metadata source')
            result.append({'id': articles[int(number)]['id'], 'score': float(score)})
        return result
    return retriever, retrieve, {'initialization_and_index_seconds': time.perf_counter() - started,
                                'ntotal': retriever.index.ntotal, 'faiss_version': faiss.__version__,
                                'index_identity': identity}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('development', 'test'), default='test')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run through SLURM')
    if args.candidate_k < 100 or args.limit is not None and args.limit < 1:
        parser.error('candidate-k must be >=100; limit must be positive')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('shard-index must be in [0, num-shards)')
    import torch
    preparation = json.loads(Path('reports/retrieval/preparation.json').read_text())
    for name, digest in preparation['prepared_sha256'].items():
        if sha(Path('data/retrieval_generated') / name) != digest:
            raise ValueError(f'prepared file changed: {name}')
    articles = read_jsonl('data/retrieval_generated/corpus.jsonl')
    corpus = {r['id']: r for r in articles}
    queries = [q for q in read_jsonl('data/retrieval_generated/queries.jsonl') if q['split'] == args.split]
    if args.limit:
        queries = queries[:args.limit]
    queries = [q for i, q in enumerate(queries) if i % args.num_shards == args.shard_index]
    if not queries or len(corpus) != len(articles) or len(articles) < args.candidate_k:
        raise ValueError('empty queries, duplicate corpus IDs or insufficient corpus size')
    gold = {r['id']: r for r in read_jsonl('data/retrieval_generated/gold.jsonl')}
    query_ids = [q['id'] for q in queries]
    protocol = {p: sha(p) for p in ('scripts/run_retrieval_benchmark.py',
        'clinical_gateway/retrieval_laya.py', 'clinical_gateway/retrieval_metrics.py',
        'clinical_gateway/retrieval_state.py', 'third_party/MedRAG/src/utils.py')}
    # Evaluation gold stays outside the candidate/reranking inputs and cache identity.
    identity = {'models': preparation['models'], 'medrag_revision': preparation['medrag_revision'],
                'corpus_sha256': preparation['prepared_sha256']['corpus.jsonl'],
                'queries_sha256': preparation['prepared_sha256']['queries.jsonl'],
                'candidate_k': args.candidate_k, 'protocol': protocol, 'split': args.split,
                'laya': {'precision': 'fp32', 'batch_size': 16, 'max_window_tokens': 256,
                         'window_overlap_tokens': 32, 'aggregation': 'max', 'threshold': None}}
    name = Path(args.output).stem
    cache = Path('.cache/retrieval/progress') / name
    candidate_store = QueryStore(cache / 'candidates.sqlite', identity, query_ids)
    rerank_store = QueryStore(cache / 'reranked.sqlite', identity, query_ids)
    initialization = {}
    if any(candidate_store.read(qid) is None for qid in query_ids):
        retriever, retrieve, initialization = upstream_retriever(preparation, articles)
        for n, query in enumerate(queries, 1):
            if candidate_store.read(query['id']) is not None:
                continue
            try:
                started = time.perf_counter()
                candidates = retrieve(query['body'], args.candidate_k)
                if len(candidates) != args.candidate_k or len({r['id'] for r in candidates}) != len(candidates):
                    raise ValueError('wrong or duplicate candidate count')
                candidate_store.save(query['id'], {'candidates': candidates,
                    'retrieval_ms': 1000 * (time.perf_counter() - started)})
            except Exception as error:
                candidate_store.save(query['id'], error=error)
            if n % 25 == 0 or n == len(queries):
                print(f'MedRAG {n}/{len(queries)}', flush=True)
        del retrieve, retriever
        gc.collect(); torch.cuda.empty_cache()
    if any(rerank_store.read(qid) is None for qid in query_ids):
        started = time.perf_counter()
        scorer = LayaReranker(preparation['models']['convaiinnovations/laya']['path'])
        initialization['laya_loading_seconds'] = time.perf_counter() - started
        scorer.score('Is this medical evidence?', [{'id': 'warmup', 'content': 'No clinical evidence is provided.'}])
        for n, query in enumerate(queries, 1):
            if rerank_store.read(query['id']) is not None:
                continue
            candidate = candidate_store.read(query['id'])
            if candidate is None:
                continue
            try:
                started = time.perf_counter()
                scores, windows = scorer.score(query['body'], [corpus[r['id']] for r in candidate['candidates']])
                ranking = rerank(candidate['candidates'], scores)
                rerank_store.save(query['id'], {'ranking': ranking, 'article_scores': scores,
                    'windows': windows, 'rerank_ms': 1000 * (time.perf_counter() - started),
                    'scoring_input_tokens': sum(w['input_tokens'] for w in windows)})
            except Exception as error:
                rerank_store.save(query['id'], error=error)
            write_report(str(Path(args.output).with_suffix('.progress.json')), {
                'requested': len(queries), 'processed': n,
                'successful_reranks': rerank_store.connection.execute('SELECT COUNT(*) FROM results WHERE error IS NULL').fetchone()[0],
                'failed_reranks': len(rerank_store.failures()), 'complete': False})
            if n % 10 == 0 or n == len(queries):
                print(f'Laya {n}/{len(queries)} failures={len(rerank_store.failures())}', flush=True)
    rows = []
    for query in queries:
        baseline = candidate_store.read(query['id']); laya = rerank_store.read(query['id'])
        if baseline is None or laya is None:
            continue
        original_ids = [r['id'] for r in baseline['candidates']]
        if set(original_ids) != set(laya['ranking']):
            raise ValueError('paired candidate pool changed')
        truth = gold[query['id']]['documents']
        base_metrics = article_metrics(original_ids, truth)
        laya_metrics = article_metrics(laya['ranking'], truth)
        if base_metrics['recall@100'] != laya_metrics['recall@100'] and args.candidate_k == 100:
            raise ValueError('candidate recall ceiling changed')
        rows.append({'id': query['id'], 'baseline': base_metrics, 'laya': laya_metrics,
                     'retrieval_ms': baseline['retrieval_ms'], 'rerank_ms': laya['rerank_ms'],
                     'scoring_input_tokens': laya['scoring_input_tokens']})
    complete = len(rows) == len(queries)
    summary = {arm: {metric: statistics.mean(r[arm][metric] for r in rows) for metric in rows[0][arm]}
               for arm in ('baseline', 'laya')} if rows else {}
    predictions_path = Path(args.output).with_suffix('.predictions.jsonl.gz')
    with gzip.open(predictions_path, 'wt') as stream:
        for query in queries:
            stream.write(json.dumps({'id': query['id'], 'baseline': candidate_store.read(query['id']),
                                    'laya': rerank_store.read(query['id'])}, allow_nan=False) + '\n')
    report = {'complete': complete, 'scope': preparation['scope'], 'split': args.split,
        'limited_cohort': args.limit is not None, 'requested': len(queries), 'succeeded': len(rows),
        'failed': len(queries) - len(rows), 'candidate_failures': candidate_store.failures(),
        'reranking_failures': rerank_store.failures(), 'summary': summary,
        'paired_differences': paired_bootstrap(rows) if complete else None,
        'timing': {field: {'mean': statistics.mean(r[field] for r in rows),
                          'median': statistics.median(r[field] for r in rows)}
                   for field in ('retrieval_ms', 'rerank_ms', 'scoring_input_tokens')} if rows else {},
        'manifest': {'settings': vars(args), 'identity': identity,
            'gold_sha256': preparation['prepared_sha256']['gold.jsonl'],
            'gpu': torch.cuda.get_device_name(), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
            'preparation_sha256': sha('reports/retrieval/preparation.json'), 'initialization': initialization},
        'predictions': {'path': str(predictions_path), 'sha256': sha(predictions_path)},
        'snippets': preparation['snippet_evaluation'],
        'metric_note': 'Gold-relative document relevance. ap@10_capped uses min(10, all gold count); unjudged is not proven irrelevant.',
        'rows': rows}
    write_report(args.output, report)
    print(json.dumps({'complete': complete, 'requested': len(queries), 'summary': summary}, indent=2), flush=True)
    if not complete:
        raise RuntimeError('incomplete paired run; successful subset is not a full benchmark')


if __name__ == '__main__':
    main()

"""Download pinned pilot inputs and encoders; never construct a corpus from gold."""
import ast
import hashlib
import json
import os
import subprocess
from pathlib import Path

from clinical_gateway.reporting import write_report


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def dump_jsonl(path, records):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run via SLURM')
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, snapshot_download
    from download_laya_ranges import download
    probe = json.loads(Path('reports/retrieval/resource_probe.json').read_text())
    upstream = Path('third_party/MedRAG')
    revision = probe['repositories']['gzxiong/MedRAG']['revision']
    if not upstream.exists():
        upstream.parent.mkdir(exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', 'https://github.com/gzxiong/MedRAG.git', str(upstream)], check=True)
    subprocess.run(['git', '-C', str(upstream), 'checkout', '--detach', revision], check=True)
    if subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip() != revision:
        raise ValueError('MedRAG revision mismatch')
    repo = 'rag-datasets/rag-mini-bioasq'
    dataset_revision = probe['datasets'][repo]['revision']
    paths = {}
    for key, filename in [('corpus', 'data/passages.parquet/part.0.parquet'),
                          ('questions', 'data/test.parquet/part.0.parquet')]:
        paths[key] = hf_hub_download(repo, filename, repo_type='dataset', revision=dataset_revision)
    out = Path('data/retrieval_generated'); out.mkdir(parents=True, exist_ok=True)
    articles = []; rejected = []; seen = set()
    corpus_rows = pq.read_table(paths['corpus']).to_pylist()
    print('Corpus schema:', list(corpus_rows[0]), flush=True)
    for row in corpus_rows:
        identifier = str(row['id'])
        text = row.get('passage')
        if not isinstance(text, str) or not text.strip():
            rejected.append({'id': identifier, 'reason': 'missing or blank passage'})
            continue
        if identifier in seen:
            raise ValueError(f'duplicate article ID {identifier}')
        seen.add(identifier)
        articles.append({'id': identifier, 'title': '', 'content': text, 'contents': text,
                         'section': 'passage', 'source': repo})
    grouped = {}; duplicates = []
    for row in pq.read_table(paths['questions']).to_pylist():
        text = row['question']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('missing question')
        normalized = ' '.join(text.casefold().split())
        key = hashlib.sha256(normalized.encode()).hexdigest()
        raw = row['relevant_passage_ids']
        gold = ast.literal_eval(raw) if isinstance(raw, str) else raw
        gold = sorted({str(x) for x in gold})
        if not gold:
            raise ValueError('question has no gold documents')
        if key in grouped:
            grouped[key]['documents'] = sorted(set(grouped[key]['documents']) | set(gold))
            duplicates.append(str(row['id']))
            continue
        grouped[key] = {'id': 'bioasq-derived-' + str(row['id']), 'body': text,
                        'documents': gold, 'question_group_sha256': key,
                        'split': 'development' if int(key[:8], 16) % 5 == 0 else 'test'}
    gold = list(grouped.values())
    queries = [{k: r[k] for k in ('id', 'body', 'split', 'question_group_sha256')} for r in gold]
    dump_jsonl(out / 'corpus.jsonl', articles)
    dump_jsonl(out / 'queries.jsonl', queries)
    dump_jsonl(out / 'gold.jsonl', gold)
    models = {}
    model_dir = Path('.cache/retrieval/models'); model_dir.mkdir(parents=True, exist_ok=True)
    for model_repo, info in probe['models'].items():
        download(repo=model_repo, revision=info['revision'])
        location = snapshot_download(model_repo, revision=info['revision'],
            allow_patterns=['config.json', 'model.safetensors', 'tokenizer*', 'vocab.txt', 'special_tokens_map.json'])
        weights_sha = sha(Path(location) / 'model.safetensors')
        expected = next(x['lfs']['sha256'] for x in info['files'] if x['rfilename'] == 'model.safetensors')
        if weights_sha != expected:
            raise ValueError('model artifact digest mismatch')
        alias = model_dir / model_repo.split('/')[-1]
        if not alias.exists():
            alias.symlink_to(Path(location).resolve(), target_is_directory=True)
        models[model_repo] = {'revision': info['revision'], 'path': str(alias), 'sha256': weights_sha}
    shared = Path('../laya-minimization/.cache/models.json')
    laya_path = json.loads(shared.read_text())['laya']
    laya_sha = sha(Path(laya_path) / 'model.safetensors')
    if laya_sha != '891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c':
        raise ValueError('expected original pretrained Laya weights')
    models['convaiinnovations/laya'] = {'path': laya_path, 'revision': '7b928d828b7b0e022f929d9bd2e44165aa270148', 'sha256': laya_sha}
    coverage = [len(set(r['documents']) & seen) / len(r['documents']) for r in gold]
    write_report('reports/retrieval/preparation.json', {
        'complete': True, 'slurm_job_id': os.environ['SLURM_JOB_ID'],
        'scope': 'public BioASQ11-derived reduced-corpus pilot; NOT official full PubMed evaluation',
        'dataset': {'repo': repo, 'revision': dataset_revision, 'raw_file_sha256': {k: sha(v) for k, v in paths.items()}},
        'medrag_revision': revision, 'models': models, 'corpus_articles': len(articles),
        'invalid_corpus_records': rejected, 'duplicate_question_rows_merged': duplicates,
        'questions': len(gold), 'split_counts': {s: sum(r['split'] == s for r in gold) for s in ('development', 'test')},
        'macro_gold_article_coverage': sum(coverage) / len(coverage),
        'questions_with_all_gold_available': sum(x == 1 for x in coverage),
        'questions_with_no_gold_available': sum(x == 0 for x in coverage),
        'prepared_sha256': {p.name: sha(p) for p in sorted(out.glob('*.jsonl'))},
        'snippet_evaluation': {'available': False, 'reason': 'derived dataset lacks official section/offset gold snippets'},
        'official_bioasq_status': 'Awaiting registered official Task B gold JSON and sufficiently sized corpus storage.'})
    print('Preparation complete:', len(articles), 'articles;', len(gold), 'questions', flush=True)


if __name__ == '__main__':
    main()

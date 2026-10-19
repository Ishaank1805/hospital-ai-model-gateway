"""Import an authorized official gold export without building a gold-selected corpus."""
import argparse
import json
import os
from pathlib import Path

from clinical_gateway.bioasq_data import official_questions
from clinical_gateway.reporting import read_jsonl, write_report
from prepare_retrieval import dump_jsonl, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Registered official Task B JSON export')
    parser.add_argument('--corpus', required=True, help='Independent frozen corpus JSONL; never gold snippets')
    parser.add_argument('--output-dir', default='data/retrieval_generated/official')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run via SLURM')
    queries, gold = official_questions(json.loads(Path(args.input).read_text()))
    articles = read_jsonl(args.corpus)
    available = {r['id'] for r in articles}
    if len(available) != len(articles):
        raise ValueError('duplicate corpus article IDs')
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    dump_jsonl(out / 'queries.jsonl', queries)
    dump_jsonl(out / 'gold.jsonl', gold)
    write_report(out / 'import_manifest.json', {'complete': True, 'job_id': os.environ['SLURM_JOB_ID'],
        'official_gold_path': args.input, 'official_gold_sha256': sha(args.input),
        'corpus_path': args.corpus, 'corpus_sha256': sha(args.corpus), 'questions': len(queries),
        'article_coverage': sum(len(set(r['documents']) & available) / len(r['documents']) for r in gold) / len(gold),
        'snippet_annotations_preserved': sum(len(r['snippets']) for r in gold),
        'note': 'Import and coverage only. Section/offset compatibility must be verified before official snippet scoring.'})


if __name__ == '__main__':
    main()

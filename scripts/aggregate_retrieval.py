"""Validate disjoint GPU shards and compute one query-weighted paired report."""
import argparse
import json
import os
from pathlib import Path
import statistics

from clinical_gateway.reporting import read_jsonl, write_report
from clinical_gateway.retrieval_metrics import paired_bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run through SLURM')
    reports = [json.loads(Path(path).read_text()) for path in args.inputs]
    reference = reports[0]
    rows = []
    shard_indices = set()
    for report in reports:
        settings = report['manifest']['settings']
        if not report['complete'] or report['limited_cohort'] or report['failed']:
            raise ValueError('cannot aggregate incomplete or limited shards')
        if report['manifest']['identity'] != reference['manifest']['identity']:
            raise ValueError('shard protocol or input mismatch')
        if report['manifest']['gold_sha256'] != reference['manifest']['gold_sha256']:
            raise ValueError('shard gold mismatch')
        if settings['num_shards'] != len(reports) or settings['shard_index'] in shard_indices:
            raise ValueError('missing or duplicate shard')
        shard_indices.add(settings['shard_index'])
        rows.extend(report['rows'])
    expected = {q['id'] for q in read_jsonl('data/retrieval_generated/queries.jsonl')
                if q['split'] == reference['split']}
    if len(rows) != len(expected) or {r['id'] for r in rows} != expected:
        raise ValueError('merged query cohort is duplicated or incomplete')
    rows.sort(key=lambda row: row['id'])
    write_report(args.output, {
        'complete': True, 'scope': reference['scope'], 'split': reference['split'],
        'requested': len(expected), 'succeeded': len(rows), 'failed': 0,
        'summary': {arm: {metric: statistics.mean(r[arm][metric] for r in rows)
                         for metric in rows[0][arm]} for arm in ('baseline', 'laya')},
        'paired_differences': paired_bootstrap(rows),
        'shards': args.inputs, 'identity': reference['manifest']['identity'],
        'gold_sha256': reference['manifest']['gold_sha256'],
        'snippets': reference['snippets'], 'slurm_job_id': os.environ['SLURM_JOB_ID'],
        'rows': rows})


if __name__ == '__main__':
    main()

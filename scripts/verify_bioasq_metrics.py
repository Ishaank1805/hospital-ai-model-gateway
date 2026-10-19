"""Cross-check document MAP against the pinned official Java evaluator."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

from clinical_gateway.reporting import write_report
from clinical_gateway.retrieval_metrics import article_metrics


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run through SLURM')
    revision = json.loads(Path('reports/retrieval/resource_probe.json').read_text())['repositories']['BioASQ/Evaluation-Measures']['revision']
    root = Path('third_party/BioASQEvaluation'); root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for relative in ('BioASQEvaluation.jar', 'lib/commons-cli-1.2.jar', 'lib/gson-2.2.4.jar', 'lib/SnowBallStemmer.jar'):
        target = root / relative; target.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://raw.githubusercontent.com/BioASQ/Evaluation-Measures/{revision}/flat/BioASQEvaluation/dist/{relative}'
        if not target.exists():
            urllib.request.urlretrieve(url, target)
        hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    cases = [('two-gold', ['a', 'b'], ['noise', 'a', 'b']),
             ('twelve-gold', [str(i) for i in range(12)], [str(i) for i in range(10)])]
    def url(identifier):
        return 'http://www.ncbi.nlm.nih.gov/pubmed/' + identifier
    golden = []; predictions = []
    for qid, truth, ranking in cases:
        common = {'id': qid, 'type': 'factoid', 'body': 'Metric verification fixture',
                  'concepts': [], 'snippets': [], 'triples': []}
        golden.append({**common, 'documents': [url(x) for x in truth]})
        predictions.append({**common, 'documents': [url(x) for x in ranking]})
    fixture_dir = Path('.cache/retrieval/metric_check'); fixture_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [('gold', golden), ('prediction', predictions)]:
        write_report(fixture_dir / f'{name}.json', {'questions': rows})
    java = shutil.which('java')
    if not java:
        raise RuntimeError('Java is required to verify the official BioASQ evaluator')
    command = [java, '-cp', f'{root}/BioASQEvaluation.jar:{root}/lib/*', 'evaluation.EvaluatorTask1b',
               '-phaseA', '-e', '9', str(fixture_dir / 'gold.json'), str(fixture_dir / 'prediction.json'), '-verbose']
    process = subprocess.run(command, capture_output=True, text=True, check=True)
    match = re.search(r'^MAP documents:\s*([0-9.eE+-]+)', process.stdout, re.MULTILINE)
    if not match:
        raise RuntimeError('Official evaluator did not emit MAP documents: ' + process.stdout + process.stderr)
    actual = float(match.group(1))
    expected = sum(article_metrics(rank, truth)['ap@10_capped'] for _, truth, rank in cases) / len(cases)
    complete = math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8)
    write_report('reports/retrieval/official_metric_verification.json', {
        'complete': complete, 'slurm_job_id': os.environ['SLURM_JOB_ID'], 'revision': revision,
        'artifact_sha256': hashes, 'official_map': actual, 'local_map': expected,
        'command': command, 'stdout': process.stdout, 'stderr': process.stderr,
        'note': 'Document MAP parity on hand-computed fixtures only; no claim of official snippet evaluation.'})
    if not complete:
        raise RuntimeError(f'MAP implementation differs from official evaluator: {expected} vs {actual}')
    print('Document MAP matches pinned official evaluator:', actual, flush=True)


if __name__ == '__main__':
    main()

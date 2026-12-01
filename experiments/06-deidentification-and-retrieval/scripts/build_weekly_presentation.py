"""Generate LaTeX result tables from pinned reports, without compiling TeX."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/presentations/2026-10-19'
REFS = {
    'Min': '606083576b07ad13c59738414038aabcae662207',
    'Privacy': 'b1a96ba',
    'Retrieval': 'c846230',
    'Utility': 'b1adf06',
    'Ishaan': 'fb933ed79ef6607c817cf48ae8698aafbd4f78f8',
}
SOURCES = []


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def load(kind, path):
    revision = git('rev-parse', REFS[kind]).strip()
    raw = git('show', f'{revision}:{path}')
    SOURCES.append((kind, revision, path, hashlib.sha256(raw.encode()).hexdigest()))
    return json.loads(raw)


def esc(value):
    return str(value).replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&').replace('#', r'\#')


def num(value, percent=False):
    if value is None:
        return '--'
    return f'{100 * value:.2f}' if percent else f'{value:.3f}'


def table(name, headers, rows):
    cols = 'l' + 'r' * (len(headers) - 1)
    body = [' & '.join(esc(v) for v in headers) + r' \\ \midrule']
    body += [' & '.join(esc(v) for v in row) + r' \\' for row in rows]
    return '\\newcommand{\\' + name + '}{%\n' + '\\begin{tabular}{' + cols + '}\n\\toprule\n' + '\n'.join(body) + '\n\\bottomrule\n\\end{tabular}%\n}\n'


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Generate and validate through SLURM')
    from build_presentation_examples import main as build_examples
    build_examples()
    tables = []
    min_base = load('Min', 'reports/laya_base_test_full.json')['summary']['laya']
    min_tuned = load('Min', 'reports/laya_tuned_test_full.json')['summary']['laya']
    assert min_base['patients'] == min_tuned['patients'] == 300
    tables.append(table('MinMainTable', ['300 test patients', 'Precision', 'Recall', 'F1', 'Tokens saved (%)'], [
        [name, num(row['precision']), num(row['recall']), num(row['f1']), f"{row['token_reduction_pct']:.2f}"]
        for name, row in [('Pretrained Laya', min_base), ('Medical fine-tune', min_tuned)]]))
    curated_base = load('Min', 'reports/laya_base_curated_full.json')['summary']['laya']
    curated_tuned = load('Min', 'reports/laya_tuned_curated_full.json')['summary']['laya']
    archived = load('Ishaan', 'reports/eval_hybrid/selector_evaluation_summary.json')
    labels = ['Full note', 'Section minimizer', 'Lexical selector', 'Hybrid PubMedBERT selector']
    rows = [[label + ' [archived]', num(row['span_precision']), num(row['span_recall']), num(row['span_f1']), f"{row['avg_reduction_pct']:.2f}"]
            for label, row in zip(labels, archived)]
    rows += [[label, num(row['precision']), num(row['recall']), num(row['f1']), f"{row['char_reduction_pct']:.2f}"]
             for label, row in [('Pretrained Laya', curated_base), ('Fine-tuned Laya', curated_tuned)]]
    tables.append(table('MinOtherTable', ['107 curated patients', 'P', 'R', 'F1', 'Chars saved (%)'], rows))
    downstream = load('Min', 'reports/laya_downstream_qa_full.json')['summary']
    tables.append(table('MinQATable', ['Qwen context', 'Token F1', 'Entity recall', 'Mean input tokens'], [
        [label, num(downstream[key]['ishaan_token_f1']), num(downstream[key]['ishaan_entity_recall']), f"{downstream[key]['input_tokens']:.0f}"]
        for key, label in [('full_note', 'Full note'), ('section_minimizer', 'Section minimizer'), ('base_laya', 'Pretrained Laya'), ('tuned_laya', 'Fine-tuned Laya')]]))
    privacy = {}
    for cohort in ('exact', 'injected'):
        report = load('Privacy', f'reports/privacy_{cohort}.json')
        summaries = report['summary']
        rows = []
        for key, label in [('original_regex_only', 'Regex only [archived]'), ('presidio_stock', 'Presidio stock [archived]'),
                           ('presidio_clinical', 'Presidio clinical [archived]'), ('pydeid', 'pyDeid [archived]'),
                           ('original_profile_assisted', 'Profile assisted [auxiliary]')]:
            row = summaries[key]
            rows.append([label] + [num(row[field], True) for field in
                         ('recall', 'exact_entity_recall', 'known_identifier_residual_rate')] +
                        ([num(row['f1'])] if cohort == 'exact' else []))
        for variant, label in [('base', 'Pretrained Laya'), ('tuned', 'Fine-tuned Laya')]:
            result = load('Privacy', f'reports/laya_privacy_{variant}_{cohort}_full.json')
            row = result['summary']['laya']
            privacy[cohort, variant] = row
            rows.append([label] + [num(row[field], True) for field in
                         ('recall', 'exact_entity_recall', 'known_identifier_residual_rate')] +
                        ([num(row['f1'])] if cohort == 'exact' else []))
        tables.append(table('Privacy' + cohort.title() + 'Table', ['Method', 'Char R (%)', 'Entity R (%)', 'Residual (%)'] + (['F1'] if cohort == 'exact' else []), rows))
    rows = []
    for cohort, label in [('exact', 'Controlled fixtures'), ('injected', 'Injected notes')]:
        d = load('Privacy', f'reports/laya_privacy_downstream_{cohort}_full.json')['summary']
        rows.append([label, num(d['base_laya']['known_identifier_output_leak'], True), num(d['tuned_laya']['known_identifier_output_leak'], True)])
    tables.append(table('PrivacyLeakTable', ['Qwen answers', 'Pretrained leak (%)', 'Fine-tuned leak (%)'], rows))
    retrieval = load('Retrieval', 'reports/retrieval/test.json')
    assert retrieval['complete'] and retrieval['succeeded'] == 3836 and retrieval['failed'] == 0
    rows = []
    for field, label in [('recall@10', 'Recall@10'), ('precision@10', 'Precision@10'), ('ap@10_capped', 'MAP@10'), ('ndcg@10', 'nDCG@10'), ('recall@50', 'Recall@50'), ('recall@100', 'Recall@100')]:
        diff = retrieval['paired_differences'][field]
        rows.append([label, num(retrieval['summary']['baseline'][field], True), num(retrieval['summary']['laya'][field], True),
                     f"{100 * diff['difference']:+.2f}", f"[{100 * diff['ci95'][0]:+.2f}, {100 * diff['ci95'][1]:+.2f}]"])
    tables.append(table('RetrievalTable', ['Metric', 'MedRAG (%)', '+ Laya (%)', 'Delta (pp)', '95% CI (pp)'], rows))
    utility = load('Utility', 'reports/rag_mirage_eval.json')
    assert utility['n'] == 7663
    rows = []
    for key, label in [('cot', 'No retrieval'), ('bm25_k5', 'BM25 top 5'), ('bm25_k32', 'BM25 top 32'), ('medcpt_k5', 'MedCPT rerank top 5'), ('laya_k5', 'Tuned Laya top 5'), ('laya_select', 'Tuned Laya select')]:
        row = utility['conditions'][key]
        rows.append([label] + [num(row['tasks'][task]['accuracy'], True) for task in ('medqa', 'medmcqa', 'pubmedqa', 'bioasq', 'mmlu')] + [num(row['average'], True)])
    tables.append(table('UtilityTable', ['Condition', 'MedQA', 'MedMCQA', 'PubMedQA', 'BioASQ', 'MMLU', 'Macro avg'], rows))
    diagnose = load('Utility', 'reports/rag_diagnose.json')
    tables.append(table('UtilityDiagnosticTable', ['Held-out ranker', 'Useful AUC', 'Useful in top 5 (%)'], [
        [label, num(diagnose['ranking_on_heldout_labels'][key]['auc_useful']), num(diagnose['ranking_on_heldout_labels'][key]['top5_useful_share'], True)]
        for key, label in [('laya', 'Fine-tuned Laya'), ('medcpt', 'MedCPT'), ('bm25', 'BM25')]]))
    # Capture these source records in the appendix even when narrative uses their counts.
    for kind, path in [('Min', 'reports/laya_minimization_training_full.json'), ('Min', 'reports/laya_experiment_sources.json'),
                       ('Privacy', 'reports/laya_privacy_training_full.json'), ('Privacy', 'reports/laya_privacy_training_sources.json'),
                       ('Utility', 'reports/rag_laya_training.json'), ('Utility', 'reports/rag_laya_data_report.json'),
                       ('Utility', 'reports/rag_medqa_labels_summary.json'), ('Utility', 'reports/rag_sources_manifest.json'),
                       ('Retrieval', 'reports/retrieval/preparation.json')]:
        load(kind, path)
    OUT.mkdir(parents=True, exist_ok=True)
    urls = 'https://github.com/Ishaank1805/hospital-ai-model-gateway'
    for kind, ref in REFS.items():
        revision = git('rev-parse', ref).strip()
        tables.append('\\newcommand{\\' + kind + 'Source}{\\href{' + urls + '/tree/' + revision + '}{' + kind + ' ' + revision[:7] + '}}\n')
    (OUT / 'results.tex').write_text('% Generated by scripts/build_weekly_presentation.py from pinned Git objects.\n' + '\n'.join(tables))
    # Preserve provenance without creating appendix slides.
    source_lines = ['% Source records. Comments only: this file adds no slides.']
    for kind, revision, path, digest in SOURCES:
        source_lines += [f'% {kind}: {urls}/blob/{revision}/{path}', f'% SHA-256: {digest}']
    (OUT / 'sources.tex').write_text('\n'.join(source_lines) + '\n')
    # Static source checks only. Never invoke a TeX engine.
    tex_files = ('main.tex', 'results.tex', 'sources.tex', 'examples.tex')
    for name in tex_files:
        text = (OUT / name).read_text()
        environments = []
        for match in re.finditer(r'\\(begin|end)\{([^}]+)\}', text):
            action, environment = match.groups()
            if action == 'begin':
                environments.append(environment)
            elif not environments or environments.pop() != environment:
                raise ValueError(f'{name}: mismatched environment {environment}')
        if environments:
            raise ValueError(f'{name}: unclosed environments {environments}')
        depth = 0
        for line in text.splitlines():
            line = re.split(r'(?<!\\)%', line)[0]
            for token in re.finditer(r'\\(?:[A-Za-z]+|.)|[{}]', line):
                if token.group() not in ('{', '}'):
                    continue
                depth += 1 if token.group() == '{' else -1
                if depth < 0:
                    raise ValueError(f'{name}: extra closing brace')
        if depth:
            raise ValueError(f'{name}: unbalanced braces')
    main_text = (OUT / 'main.tex').read_text()
    frame_count = sum(len(re.findall(r'\\begin\{frame\}', (OUT / name).read_text()))
                      for name in tex_files)
    if frame_count != 10:
        raise ValueError(f'Expected five corrected slides and five examples, got {frame_count}')
    expected_examples = ['MinExample', 'PrivacyExample', 'RetrievalExample', 'UtilityExample', 'RouterExample']
    if re.findall(r'\\end\{frame\}\s*\\([A-Za-z]+Example)', main_text) != expected_examples:
        raise ValueError('Each corrected slide must be followed by its example')
    for included in re.findall(r'\\input\{([^}]+)\}', main_text):
        if not (OUT / included).is_file():
            raise ValueError(f'missing input {included}')
    definitions = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', (OUT / 'results.tex').read_text()))
    used = set(re.findall(r'\\([A-Za-z]+(?:Table|Source))\b', main_text))
    if used - definitions:
        raise ValueError(f'missing generated macros: {used - definitions}')
    archive = OUT / 'laya_slides_with_examples.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in tex_files:
            bundle.write(OUT / name, arcname=name)
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != set(tex_files) or bundle.testzip() is not None:
            raise ValueError('Overleaf archive is incomplete or corrupt')
    print(f'Generated {len(SOURCES)} source references and {len(tables) - len(REFS)} tables; no TeX compilation.')
    print('Static checks passed: environments, braces, included files, and result macros.')
    print(f'Frame count verified: {frame_count}, five corrected slides alternating with five examples.')
    print('Overleaf ZIP verified: main.tex, results.tex, sources.tex, examples.tex.')


if __name__ == '__main__':
    main()

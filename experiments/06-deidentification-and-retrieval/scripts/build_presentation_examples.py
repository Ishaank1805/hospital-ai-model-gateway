"""Build simple slides from recorded examples. No inference or TeX compilation."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/presentations/2026-10-19'
MEDQA_URL = ('https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/'
             '0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18/phrases_no_exclude_train.jsonl')


def tex(value):
    replacements = {'\\': r'\textbackslash{}', '{': r'\{', '}': r'\}',
                    '$': r'\$', '&': r'\&', '#': r'\#', '%': r'\%',
                    '_': r'\_', '^': r'\textasciicircum{}', '~': r'\textasciitilde{}'}
    return ''.join(replacements.get(char, char) for char in str(value))


def git_text(ref, path):
    return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT, text=True)


def git_json(ref, path):
    return json.loads(git_text(ref, path))


def records(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def frame(macro, title, body, source):
    return ('\\newcommand{\\' + macro + '}{%\n' + r'\begin{frame}{' + title + '}\n' +
            '\\small\n' + body + '\n\\sources{' + source + '}\n' +
            '\\end{frame}%\n}\n')


def block(title, text):
    return r'\begin{block}{' + title + '}\n' + text + '\n' + r'\end{block}' + '\n'


def medqa_example():
    cache = ROOT / '.cache/presentation/medqa-example.json'
    if cache.exists():
        result = json.loads(cache.read_text())
        if result['source'] != MEDQA_URL:
            raise ValueError('MedQA source changed')
        return result
    rows = []
    # Read at most 100 records, rather than downloading another complete corpus.
    with urllib.request.urlopen(MEDQA_URL, timeout=60) as stream:
        for index in range(100):
            raw = stream.readline()
            if not raw:
                break
            row = json.loads(raw)
            rows.append((len(row['question']), index, row, hashlib.sha256(raw).hexdigest()))
    _, index, row, digest = min(rows)
    result = {'source': MEDQA_URL, 'line_index_zero_based': index,
              'line_sha256': digest, 'record': row}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2))
    return result


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Build examples through SLURM')
    output = ['% Generated from recorded examples; no new model inference.']
    # Minimization: exact sentence text and scores, joined by source offsets.
    dataset = [json.loads(line) for line in git_text('6060835', 'data/selector_test.jsonl').split('\n') if line]
    case = next(row for row in dataset if str(row['patient_id']) == '20150')
    result = next(row for row in git_json('6060835', 'reports/laya_tuned_test_full.json')['rows']
                  if str(row['patient_id']) == '20150' and row['method'] == 'laya')
    selected = next(line for line in result['selection']['text'].split('\n')
                    if line.startswith('The patient was diagnosed'))
    discarded = "The patient's medical and ophthalmic history was unremarkable."
    assert selected in case['note'] and discarded in case['note']
    assert discarded not in result['selection']['text']
    scored = {case['note'][start:end]: score for (start, end), score in zip(
        result['selection']['metadata']['all_spans'], result['selection']['metadata']['all_scores'])}
    body = block('Dataset question', tex(case['question']))
    body += block('One sentence from the actual fine-tuned Laya output', tex(selected))
    body += ('\\begin{itemize}\n' +
             r'\item Kept this sentence: score ' + f'{scored[selected]:.4f}' + '.\n' +
             r'\item Dropped: ``' + tex(discarded) + "'' Score " + f'{scored[discarded]:.4f}' + '.\n' +
             r'\item Full case: ' + f"{result['input_tokens']} input tokens $\\to$ {result['selected_tokens']} selected tokens. " +
             'The box shows one selected sentence, not the entire output.\n' + r'\end{itemize}')
    output.append(frame('MinExample', 'Example: keep the diagnosis and treatment', body,
                        r'\MinSource, test patient 20150; selector test data and tuned test report.'))
    # Privacy: retain the model's wrong EMAIL tag and missed phone number verbatim.
    privacy_data = [json.loads(line) for line in git_text('b1a96ba', 'data/privacy_fixtures.jsonl').split('\n') if line]
    privacy_case = next(row for row in privacy_data if row['patient_id'] == 'synthetic-2')
    privacy_result = next(row for row in git_json('b1a96ba', 'reports/laya_privacy_tuned_exact_full.json')['rows']
                          if row['patient_id'] == 'synthetic-2')
    phone = privacy_case['synthetic_profile']['phone']
    assert phone in privacy_result['redaction']['text']
    marked = tex(privacy_result['redaction']['text']).replace(tex(phone), r'\alert{' + tex(phone) + '}')
    body = block('Synthetic dataset note', tex(privacy_case['note']))
    body += block('Actual fine-tuned Laya output', marked)
    body += (r'\begin{itemize}' + '\n' +
             r'\item Names and email are masked, but the phone number remains visible.' + '\n' +
             r'\item The MRN is masked with the wrong tag, \texttt{[EMAIL]}. Both mistakes are preserved from the recorded output.' + '\n' +
             r'\item Clinical text such as \textit{No fever} and \textit{warfarin 0.5 mg} is preserved.' + '\n' + r'\end{itemize}')
    output.append(frame('PrivacyExample', 'Example: a missed phone number', body,
                        r'\PrivacySource, controlled fixture synthetic-2. All identifiers here are synthetic.'))
    # Retrieval: join question, gold PMID, corpus passage and actual saved ranking.
    question = next(row for row in records(ROOT / 'data/retrieval_generated/queries.jsonl')
                    if row['id'] == 'bioasq-derived-1911')
    gold = next(row for row in records(ROOT / 'data/retrieval_generated/gold.jsonl')
                if row['id'] == question['id'])
    article = next(row for row in records(ROOT / 'data/retrieval_generated/corpus.jsonl')
                   if row['id'] == '15884297')
    prediction = None
    for shard in range(4):
        with gzip.open(ROOT / f'reports/retrieval/test-shard-{shard}.predictions.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                if row['id'] == question['id']:
                    prediction = row
                    break
        if prediction:
            break
    assert prediction is not None and article['id'] in gold['documents']
    base_ids = [row['id'] for row in prediction['baseline']['candidates']]
    base_rank = base_ids.index(article['id']) + 1
    laya_rank = prediction['laya']['ranking'].index(article['id']) + 1
    passage = ' '.join(article['content'].split()).split('. ')[0] + '.'
    score = prediction['laya']['article_scores'][article['id']]
    body = block('Actual BioASQ-derived question', tex(question['body']))
    body += block('A gold-relevant article, PMID 15884297: first sentence', tex(passage))
    body += (r'\begin{center}\begin{tabular}{lr}\toprule' + '\n' +
             'Recorded result for this article & Value \\\\ \\midrule\n' +
             f'MedRAG rank & {base_rank} \\\\\n' +
             f'Rank after pretrained Laya & {laya_rank} \\\\\n' +
             f'Laya relevance score & {score:.4f} \\\\\n' +
             r'\bottomrule\end{tabular}\end{center}' + '\n' +
             'The article moves out of the top ten. This is one concrete failure case, not the average score.')
    output.append(frame('RetrievalExample', 'Example: relevant evidence moves down the ranking', body,
                        r'\RetrievalSource, query bioasq-derived-1911 and saved shard predictions.'))
    # The utility branch exports a real validation output but not that case's input.
    # Do not attach it to a different question or manufacture its missing passage.
    medqa = medqa_example()
    utility = git_json('b1adf06', 'reports/rag_laya_training.json')['reload_check']['actual']['useful']
    item = medqa['record']
    body = block('An actual MedQA training question', tex(item['question']))
    body += (r'Dataset answer: \textbf{' + tex(item['answer_idx']) + ': ' + tex(item['answer']) + '}. ' +
             'A passage gets a positive training label if it increases Qwen\'s probability of the correct option by at least 0.10.\n')
    body += block('Separately recorded Laya validation output',
                  r'\texttt{useful.noul = ' + str(utility['noul']) + r'}\qquad ' +
                  r'\texttt{confidence = ' + str(utility['confidence']) + '}\n\n' +
                  r'At a 0.5 selection threshold: \textbf{do not select this passage}.')
    body += (r'\footnotesize The logged output is from a different validation case. Its question/passage was not exported, '
             r'so this slide does not claim that Laya produced that score for the question above.')
    output.append(frame('UtilityExample', 'Example: a usefulness label and a saved model output', body,
                        r'\UtilitySource, training reload check; pinned MedQA train record 92 (zero-based).'))
    output += [f'% MedQA input: {MEDQA_URL}', f"% MedQA record SHA-256: {medqa['line_sha256']}"]
    # A plan can have a worked example, but cannot be presented as a measured run.
    body = block('Use the same real note as the minimization example',
                 tex(selected))
    body += r'\textbf{Proposed routing stages; this pipeline has not been benchmarked.}' + '\n'
    body += (r'\begin{enumerate}' + '\n' +
             r'\item Run Presidio before sending patient-containing text onward.' + '\n' +
             r'\item Compare PubMedBERT and fine-tuned Laya for selecting the relevant note evidence.' + '\n' +
             r'\item Let one SLM extract the diagnosis and another extract the treatment.' + '\n' +
             r'\item Check the combined answer against the evidence; abstain if the required evidence is missing.' + '\n' +
             r'\end{enumerate}' + '\n')
    body += 'The quoted note supports Coats disease and the listed treatments. Outputs for the proposed SLM stages have not been run.'
    output.append(frame('RouterExample', 'Example: turn one question into smaller stages', body,
                        r'\MinSource, patient 20150. Note text is recorded; routing stages are a proposal.'))
    pdf = OUT / 'Hospital_gateway__Laya_experiment_review.pdf'
    if pdf.exists():
        output.append('% Corrected source PDF SHA-256: ' + hashlib.sha256(pdf.read_bytes()).hexdigest())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'examples.tex').write_text('\n'.join(output))
    print('Built five example slides from source records; no model run or TeX compilation.')
    print(f'Checked example: PMID {article["id"]}, rank {base_rank} -> {laya_rank}, score {score}.')


if __name__ == '__main__':
    main()

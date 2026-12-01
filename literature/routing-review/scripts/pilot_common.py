"""Shared pieces of the specialist routing pilot (docs/pilot_prereg.md): pool, cards, correctness, scoring."""
import collections, json, random
from pathlib import Path

TASKS = ['medqa', 'medmcqa', 'pubmedqa', 'bioasq', 'mmlu']
TASK_NAMES = {'medqa': 'MedQA (USMLE-style vignettes)', 'medmcqa': 'MedMCQA (Indian medical entrance exams)',
              'pubmedqa': 'PubMedQA (yes/no/maybe from research abstracts)', 'bioasq': 'BioASQ (yes/no biomedical literature)',
              'mmlu': 'MMLU medical subjects'}
MEDIPHI = ('Phi-3.5-mini-instruct (3.8B) merged back with SLERP at 10% after fine-tuning on')
POOL = {  # tag: static card fields; validation accuracy is added from our runs
    'mediphi_pubmed': dict(name='MediPhi-PubMed', size='3.8B', reasoning='no', io='text in, text out',
                           training=f'{MEDIPHI} PubMed (biomedical research abstracts)', specialty='biomedical literature'),
    'mediphi_clinical': dict(name='MediPhi-Clinical', size='3.8B', reasoning='no', io='text in, text out',
                             training=f'{MEDIPHI} open-source clinical documents (synthetic clinical notes)', specialty='clinical notes'),
    'mediphi_medwiki': dict(name='MediPhi-MedWiki', size='3.8B', reasoning='no', io='text in, text out',
                            training=f'{MEDIPHI} medical Wikipedia', specialty='general medical knowledge'),
    'mediphi_guidelines': dict(name='MediPhi-Guidelines', size='3.8B', reasoning='no', io='text in, text out',
                               training=f'{MEDIPHI} clinical practice guidelines', specialty='clinical guidelines'),
    'mediphi_medcode': dict(name='MediPhi-MedCode', size='3.8B', reasoning='no', io='text in, text out',
                            training=f'{MEDIPHI} medical coding data', specialty='medical coding'),
    'mediphi_instruct': dict(name='MediPhi-Instruct', size='3.8B', reasoning='no', io='text in, text out',
                             training='the five MediPhi experts merged into one model (BreadCrumbs), then aligned on the MediFlow clinical-task corpus',
                             specialty='general clinical NLP'),
    'ultramedical': dict(name='Llama-3.1-8B-UltraMedical', size='8B', reasoning='no', io='text in, text out',
                         training='Llama-3.1-8B-Instruct with SFT and preference learning (DPO, KTO) on UltraMedical, 410k biomedical instructions',
                         specialty='medical exams, literature comprehension and clinical knowledge'),
}

def read(path):
    return [json.loads(l) for l in open(path)]

def correctness(answer_dir, tags, seeds=(1, 2)):
    """correct[tag][id] = 1 only if every run gives the gold letter (docs/pilot_prereg.md)."""
    out, runs = {}, {}
    for tag in tags:
        per = [{r['id']: r['choice'] == r['answer'] for r in read(Path(answer_dir) / f'{tag}_s{s}.jsonl')} for s in seeds]
        out[tag] = {i: int(all(p[i] for p in per)) for i in per[0]}
        runs[tag] = per
    return out, runs

def accuracy(correct, ids):
    return sum(correct[i] for i in ids) / len(ids)

def card(fields, val_acc):
    scores = '; '.join(f'{TASK_NAMES.get(t, t)}: {a:.1%}' for t, a in val_acc.items())
    return (f"Name: {fields['name']}\nSize: {fields['size']} parameters\nReasoning model: {fields['reasoning']}\n"
            f"Training data: {fields['training']}\nInputs and outputs: {fields['io']}\nSpecialty: {fields['specialty']}\n"
            f"Accuracy on validation questions: {scores}")

def bootstrap_diff(a, b, tasks_of, n=10000, seed=20261029):
    """Paired bootstrap of mean(a) - mean(b) over questions, resampled within task. a, b: {id: 0/1}."""
    by_task = collections.defaultdict(list)
    for i in a: by_task[tasks_of[i]].append(i)
    rng = random.Random(seed); total = sum(len(v) for v in by_task.values()); diffs = []
    for _ in range(n):
        s = 0
        for ids in by_task.values():
            for _ in ids:
                i = ids[rng.randrange(len(ids))]; s += a[i] - b[i]
        diffs.append(s / total)
    diffs.sort()
    return sum(a[i] - b[i] for i in a) / total, diffs[int(.025 * n)], diffs[int(.975 * n) - 1]

def kev_picks(kev_rows, order):
    """Pick the model with the highest yes-probability; ties go to the first in pool order."""
    return {r['id']: max(order, key=lambda t: (r['probs'][t], -order.index(t))) for r in kev_rows}

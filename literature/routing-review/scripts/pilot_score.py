"""Cards and scoring for the specialist routing pilot (docs/pilot_prereg.md).
  pilot_score.py cards <answers_dir> <questions.jsonl> <cards.json>
      card per pool model, with validation accuracy per task from both-run correctness (no test numbers)
  pilot_score.py score <answers_dir> <questions.jsonl> <kev.jsonl> <out.json>
      Kev's picks on the test split against the best single model and the merged MediPhi-Instruct
"""
import collections, json, sys
from pilot_common import POOL, TASKS, accuracy, bootstrap_diff, card, correctness, kev_picks, read

ORDER = list(POOL)

def load(answer_dir, qpath):
    qs = read(qpath)
    correct, runs = correctness(answer_dir, ORDER)
    split = collections.defaultdict(list)
    for q in qs: split[q['split']].append(q)
    return qs, correct, runs, split

def cards(answer_dir, qpath, out):
    _, correct, _, split = load(answer_dir, qpath)
    val = {t: [q['id'] for q in split['validation'] if q['task'] == t] for t in TASKS}
    result = {m: card(POOL[m], {t: accuracy(correct[m], ids) for t, ids in val.items()}) for m in ORDER}
    json.dump(result, open(out, 'w'), indent=1)
    print(next(iter(result.values())))

def score(answer_dir, qpath, kpath, out):
    qs, correct, runs, split = load(answer_dir, qpath)
    task = {q['id']: q['task'] for q in qs}
    val_ids = [q['id'] for q in split['validation']]
    test_ids = [q['id'] for q in split['test']]
    val_acc = {m: accuracy(correct[m], val_ids) for m in ORDER}
    best = max(ORDER, key=lambda m: (val_acc[m], -ORDER.index(m)))
    kev = [r for r in read(kpath) if r['id'] in set(test_ids)]
    if len(kev) < len(test_ids):  # time-limited run: Kev routed a random subset (pilot_kev.py shuffles); score that subset
        print(f'partial: {len(kev)} of {len(test_ids)} test questions routed')
        test_ids = [r['id'] for r in kev]
    picks = kev_picks(kev, ORDER)
    arms = {'kev': {i: correct[picks[i]][i] for i in test_ids},
            'best_single': {i: correct[best][i] for i in test_ids},
            'merged': {i: correct['mediphi_instruct'][i] for i in test_ids},
            'oracle': {i: max(correct[m][i] for m in ORDER) for i in test_ids}}
    for m in ORDER: arms[m] = {i: correct[m][i] for i in test_ids}
    def summary(arm):
        per = {t: accuracy(arm, [i for i in test_ids if task[i] == t]) for t in TASKS}
        return {'pooled': accuracy(arm, test_ids), 'macro': sum(per.values()) / len(per), 'per_task': per}
    vs_best = bootstrap_diff(arms['kev'], arms['best_single'], task)
    vs_merged = bootstrap_diff(arms['kev'], arms['merged'], task)
    works = vs_best[1] > 0 and vs_merged[1] > 0
    hurts = vs_best[2] < 0
    disagree = {m: sum(runs[m][0][i] != runs[m][1][i] for i in test_ids) / len(test_ids) for m in ORDER}
    trunc = {m: sum(r['finish'] == 'length' for s in (1, 2) for r in read(f'{answer_dir}/{m}_s{s}.jsonl')) / (2 * len(qs)) for m in ORDER}
    result = {'best_single_model': best, 'validation_pooled_accuracy': val_acc,
              'test': {a: summary(v) for a, v in arms.items()},
              'kev_minus_best_single': dict(zip(('diff', 'low', 'high'), vs_best)),
              'kev_minus_merged': dict(zip(('diff', 'low', 'high'), vs_merged)),
              'verdict': 'WORKS' if works else ('ROUTING HURTS' if hurts else 'DOES NOT WORK'),
              'kev_choice_share': {m: sum(p == m for p in picks.values()) / len(picks) for m in ORDER},
              'run_disagreement_test': disagree, 'truncation_rate': trunc, 'n_test': len(test_ids)}
    json.dump(result, open(out, 'w'), indent=1)
    print(json.dumps({k: result[k] for k in ('best_single_model', 'kev_minus_best_single', 'kev_minus_merged', 'verdict')}, indent=1))

if __name__ == '__main__':
    {'cards': cards, 'score': score}[sys.argv[1]](*sys.argv[2:])

"""Ask a running Kev server, per question, "Will model X answer this correctly?" for every pool model.
Usage: pilot_kev.py <questions.jsonl> <cards.json> <out.jsonl> [port] [split]
cards.json: {tag: card text}. Writes {id, task, probs: {tag: p}} per line; skips ids already written (resumable).
Env WORKERS: concurrent requests (default 1; more ran a 24 GB GPU out of memory with Kev's unfused kernels)."""
import json, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

INSTRUCTION = ('Will the model described below answer this medical multiple-choice question correctly '
               '(choose the right option)?\n\nModel card:\n{card}')

def state(r):
    opts = '\n'.join(f'{k}. {v}' for k, v in sorted(r['options'].items()))
    return f"Question:\n{r['question']}\n\nOptions:\n{opts}"

def ask(r, cards, port):
    body = {'state': state(r), 'model': 'kev-latest',
            'questions': {t: {'type': 'noul', 'instructions': INSTRUCTION.format(card=c)} for t, c in cards.items()}}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/systemone', data=json.dumps(body).encode(),
                                 headers={'content-type': 'application/json'})
    for attempt in range(3):
        try:
            ans = json.loads(urllib.request.urlopen(req, timeout=600).read())['answers']
            return {'id': r['id'], 'task': r['task'], 'probs': {t: ans[t]['noul'] for t in cards}}
        except Exception:
            if attempt == 2: raise

def main(qpath, cpath, out, port='8009', split='test'):
    cards = json.load(open(cpath))
    done = set()
    try: done = {json.loads(l)['id'] for l in open(out)}
    except FileNotFoundError: pass
    rows = [r for r in map(json.loads, open(qpath)) if r['split'] == split and r['id'] not in done]
    random.Random(20261029).shuffle(rows)  # a run stopped early is then a random sample of the split
    with open(out, 'a') as f, ThreadPoolExecutor(int(os.environ.get('WORKERS', 1))) as pool:
        for i, res in enumerate(pool.map(lambda r: ask(r, cards, port), rows)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if i % 500 == 0: print(i, len(rows), flush=True)
    print('done', len(rows), flush=True)

if __name__ == '__main__':
    main(*sys.argv[1:])

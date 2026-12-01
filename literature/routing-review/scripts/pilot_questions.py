"""Build the pilot question file from MIRAGE: id, task, question, options, answer, split.
Split: 30% validation / 70% test by a fixed hash of the question id (docs/pilot_prereg.md).
Usage: pilot_questions.py <mirage_all_bm25.jsonl> <out.jsonl>"""
import collections, hashlib, json, sys

def split(qid):
    return 'validation' if int(hashlib.sha256(qid.encode()).hexdigest(), 16) % 100 < 30 else 'test'

def main(src, dst):
    count = collections.Counter()
    with open(dst, 'w') as f:
        for line in open(src):
            r = json.loads(line)
            row = {k: r[k] for k in ('id', 'task', 'question', 'options', 'answer')}
            row['split'] = split(r['id'])
            count[r['task'], row['split']] += 1
            f.write(json.dumps(row) + '\n')
    for task in sorted({t for t, _ in count}):
        v, t = count[task, 'validation'], count[task, 'test']
        assert 0.2 < v / (v + t) < 0.4, (task, v, t)  # self-check: about 30% validation per task
        print(task, 'validation', v, 'test', t)

if __name__ == '__main__':
    main(*sys.argv[1:3])

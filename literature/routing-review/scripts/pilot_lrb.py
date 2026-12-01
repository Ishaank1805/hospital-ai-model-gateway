"""Pilot 2 (docs/pilot_prereg.md): Kev routing over LLMRouterBench's 20 models on MedQA, from their released
single-run results (bench-release.tar.gz, NPULH/LLMRouterBench).
  pilot_lrb.py prepare <bench-release/medqa/test> <outdir>   questions.jsonl, correct.json, cards.json
  pilot_lrb.py score <outdir> <kev.jsonl> <out.json>
"""
import glob, hashlib, json, os, re, sys
from pilot_common import accuracy, bootstrap_diff, kev_picks, read

# name: (size, training data, specialty); reasoning is measured from how LLMRouterBench ran each model (see below)
MODELS = {
    'cogito-v1-preview-llama-8B': ('8B', 'Llama 3.1 8B trained by Deep Cogito with iterated distillation; hybrid reasoning', 'general assistant'),
    'DeepHermes-3-Llama-3-8B-Preview': ('8B', 'Llama 3.1 8B fine-tuned by Nous Research on Hermes 3 data, with optional long reasoning', 'general assistant'),
    'DeepSeek-R1-0528-Qwen3-8B': ('8B', 'Qwen3-8B distilled from DeepSeek-R1-0528 reasoning traces', 'math and general reasoning'),
    'DeepSeek-R1-Distill-Qwen-7B': ('7B', 'Qwen2.5-Math-7B distilled from DeepSeek-R1 reasoning traces', 'math reasoning'),
    'Fin-R1': ('7B', 'Qwen2.5-7B fine-tuned with SFT and RL on financial reasoning data', 'finance'),
    'gemma-2-9b-it': ('9B', 'Google Gemma 2 instruction-tuned on general web, code and math data', 'general assistant'),
    'glm-4-9b-chat': ('9B', 'Zhipu GLM-4 chat model trained on Chinese and English general data', 'general assistant'),
    'GLM-Z1-9B-0414': ('9B', 'GLM-4 9B trained with reinforcement learning for deep reasoning', 'math and code reasoning'),
    'granite-3.3-8b-instruct': ('8B', 'IBM Granite 3.3 instruction-tuned on enterprise, code and reasoning data', 'enterprise assistant'),
    'Intern-S1-mini': ('8B', 'Shanghai AI Lab scientific model on Qwen3-8B, trained on large scientific corpora', 'science reasoning'),
    'internlm3-8b-instruct': ('8B', 'Shanghai AI Lab InternLM3 instruction-tuned on general data', 'general assistant'),
    'Llama-3.1-8B-Instruct': ('8B', 'Meta Llama 3.1 instruction-tuned on general data', 'general assistant'),
    'Llama-3.1-8B-UltraMedical': ('8B', 'Llama-3.1-8B-Instruct with SFT and preference learning on UltraMedical, 410k biomedical instructions', 'medical exams, literature and clinical knowledge'),
    'Llama-3.1-Nemotron-Nano-8B-v1': ('8B', 'NVIDIA post-trained Llama 3.1 8B for reasoning, chat and tool use', 'reasoning and chat'),
    'MiMo-7B-RL-0530': ('7B', 'Xiaomi MiMo trained from scratch, then reinforcement learning on math and code', 'math and code reasoning'),
    'MiniCPM4.1-8B': ('8B', 'OpenBMB MiniCPM 4.1, efficient model with hybrid reasoning', 'general assistant'),
    'NVIDIA-Nemotron-Nano-9B-v2': ('9B', 'NVIDIA hybrid Mamba-Transformer trained for reasoning and chat', 'reasoning and chat'),
    'OpenThinker3-7B': ('7B', 'Qwen2.5-7B fine-tuned on OpenThoughts3 math, code and science reasoning traces', 'math, code and science reasoning'),
    'Qwen2.5-Coder-7B-Instruct': ('7B', 'Qwen2.5 trained on code-heavy data', 'programming'),
    'Qwen3-8B': ('8B', 'Alibaba Qwen3 general model with hybrid thinking', 'general assistant and reasoning'),
}

def split(qid):  # same rule as pilot_questions.py
    return 'validation' if int(hashlib.sha256(qid.encode()).hexdigest(), 16) % 100 < 30 else 'test'

def options(prompt):
    opts = dict(re.findall(r'^([A-E])\. (.+)$', prompt, re.M))
    assert len(opts) >= 4, prompt[-300:]
    return opts

def prepare(src, outdir):
    os.makedirs(outdir, exist_ok=True)
    recs = {m: json.load(open(glob.glob(f'{src}/{m}/*.json')[0]))['records'] for m in MODELS}
    assert all(len(r) == 1273 for r in recs.values())
    base = recs['Qwen3-8B']
    qs = [{'id': f"lrb_medqa/{r['index']}", 'task': 'medqa', 'question': r['origin_query'], 'options': options(r['prompt']),
           'answer': r['ground_truth'], 'split': split(f"lrb_medqa/{r['index']}")} for r in base]
    for m, rs in recs.items():  # every model answered the same questions in the same order
        assert [r['index'] for r in rs] == [r['index'] for r in base] and all(a['ground_truth'] == b['ground_truth'] for a, b in zip(rs, base))
    correct = {m: {f"lrb_medqa/{r['index']}": int(r['score'] >= 1) for r in rs} for m, rs in recs.items()}
    val = {q['id'] for q in qs if q['split'] == 'validation'}
    cards = {}
    for m, (size, training, specialty) in MODELS.items():
        think = sum('think>' in (r.get('raw_output') or '') for r in recs[m] if f"lrb_medqa/{r['index']}" in val) / len(val)
        acc = accuracy(correct[m], sorted(val))
        cards[m] = (f"Name: {m}\nSize: {size} parameters\nReasoning model: {'yes' if think > .5 else 'no'}\nTraining data: {training}\n"
                    f"Inputs and outputs: text in, text out\nSpecialty: {specialty}\nAccuracy on validation questions: MedQA (USMLE-style vignettes): {acc:.1%}")
    with open(f'{outdir}/questions.jsonl', 'w') as f:
        for q in qs: f.write(json.dumps(q) + '\n')
    json.dump(correct, open(f'{outdir}/correct.json', 'w'))
    json.dump(cards, open(f'{outdir}/cards.json', 'w'), indent=1)
    print(len(qs), 'questions,', len(val), 'validation;', cards['Llama-3.1-8B-UltraMedical'])

def score(outdir, kpath, out):
    qs = read(f'{outdir}/questions.jsonl'); correct = json.load(open(f'{outdir}/correct.json')); order = list(MODELS)
    val = [q['id'] for q in qs if q['split'] == 'validation']; test = [q['id'] for q in qs if q['split'] == 'test']
    val_acc = {m: accuracy(correct[m], val) for m in order}
    best = max(order, key=lambda m: (val_acc[m], -order.index(m)))
    kev = [r for r in read(kpath) if r['id'] in set(test)]
    assert len(kev) == len(test), (len(kev), len(test))
    picks = kev_picks(kev, order); task = {i: 'medqa' for i in test}
    arms = {'kev': {i: correct[picks[i]][i] for i in test}, 'best_single': {i: correct[best][i] for i in test},
            'oracle': {i: max(correct[m][i] for m in order) for i in test}}
    diff = bootstrap_diff(arms['kev'], arms['best_single'], task)
    result = {'best_single_model': best, 'validation_accuracy': val_acc,
              'test_accuracy': {a: accuracy(v, test) for a, v in arms.items()} | {m: accuracy(correct[m], test) for m in order},
              'kev_minus_best_single': dict(zip(('diff', 'low', 'high'), diff)),
              'verdict': 'WORKS' if diff[1] > 0 else ('ROUTING HURTS' if diff[2] < 0 else 'DOES NOT WORK'),
              'kev_choice_share': {m: sum(p == m for p in picks.values()) / len(picks) for m in order}, 'n_test': len(test)}
    json.dump(result, open(out, 'w'), indent=1)
    print(json.dumps({k: result[k] for k in ('best_single_model', 'kev_minus_best_single', 'verdict')}, indent=1))

if __name__ == '__main__':
    {'prepare': prepare, 'score': score}[sys.argv[1]](*sys.argv[2:])

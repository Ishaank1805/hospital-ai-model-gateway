"""Answer every pilot question with one model (vLLM), in one question order.
Prompt: the repaired prompt from scripts/rag_reader_fix.py (vikesh/exp/rag-reader-fix, e393612), no documents,
output constrained to JSON whose answer_choice is one of the question's option letters.
Env: MODEL (path), TAG (output name), ORDER_SEEDS (comma list of question orders, all answered after one model
load), GPU_UTIL, LIMIT (first N in each order, smoke test), QUESTIONS (default questions.jsonl), OUT (default
answers), LOADED_FLAG (file touched once weights are on the GPU, so the caller may delete them from disk).
Writes OUT/<TAG>_s<seed>.jsonl via a .part file per order."""
import json, os, random, re, time
from pathlib import Path

SYSTEM = '''You are a helpful medical expert, and your task is to answer a multi-choice medical question. Documents retrieved from medical textbooks may be provided. If provided, they may or may not be relevant: use them only if they help, and otherwise answer from your own medical knowledge. Never conclude that the answer is not in the documents; you must always choose exactly one of the provided options. Please first think step-by-step and then choose the answer from the provided options. Organize your output in a json formatted as Dict{"step_by_step_thinking": Str(explanation), "answer_choice": Str{A/B/C/...}}. Your responses will be used for research purposes only, so please have a definite answer.'''

def user(question, options):
    opts = '\n'.join(f'{k}. {v}' for k, v in sorted(options.items()))
    return f'Here is the question:\n{question}\n\nHere are the potential choices:\n{opts}\n\nPlease think step-by-step and generate your output in json:'

def schema(options):
    return {'type': 'object', 'properties': {'step_by_step_thinking': {'type': 'string'},
            'answer_choice': {'type': 'string', 'enum': sorted(options)}},
            'required': ['step_by_step_thinking', 'answer_choice'], 'additionalProperties': False}

def parse(text, options):
    try:
        c = json.loads(text).get('answer_choice')
    except (json.JSONDecodeError, AttributeError):
        m = re.search(r'"answer_choice"\s*:\s*"([A-Z])"', text)
        c = m.group(1) if m else None
    return c if c in options else None

def main():
    allrows = [json.loads(l) for l in open(os.environ.get('QUESTIONS', 'questions.jsonl'))]
    out = Path(os.environ.get('OUT', 'answers')); out.mkdir(exist_ok=True)
    seeds = [int(x) for x in os.environ['ORDER_SEEDS'].split(',')]
    todo = [s for s in seeds if not (out / f"{os.environ['TAG']}_s{s}.jsonl").exists()]
    if not todo: return
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    llm = LLM(model=os.environ['MODEL'], gpu_memory_utilization=float(os.environ.get('GPU_UTIL', .85)),
              max_model_len=4096, seed=0)
    if os.environ.get('LOADED_FLAG'): Path(os.environ['LOADED_FLAG']).touch()
    for seed in todo:
        rows = list(allrows); random.Random(seed).shuffle(rows)
        if os.environ.get('LIMIT'): rows = rows[:int(os.environ['LIMIT'])]
        path = out / f"{os.environ['TAG']}_s{seed}.jsonl"
        msgs = [[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user(r['question'], r['options'])}] for r in rows]
        params = [SamplingParams(temperature=0, max_tokens=3072, structured_outputs=StructuredOutputsParams(json=schema(r['options']))) for r in rows]
        start = time.time()
        outs = llm.chat(msgs, params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
        part = path.with_name(path.name + '.part')
        with open(part, 'w') as f:
            for r, o in zip(rows, outs):
                g = o.outputs[0]
                f.write(json.dumps({'id': r['id'], 'task': r['task'], 'choice': parse(g.text, r['options']), 'answer': r['answer'],
                                    'finish': g.finish_reason, 'output_tokens': len(g.token_ids)}) + '\n')
        part.rename(path)
        print(path.name, f'{time.time() - start:.0f}s', flush=True)

if __name__ == '__main__':
    main()

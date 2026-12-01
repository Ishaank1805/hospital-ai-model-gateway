"""Per-chart next-token training of a temporary rank-8 output-head adapter."""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

RANK = 8
SIZE = "15852e8c16360a2fea060d615a32b45270f8a8fc"
with gzip.open("cohort.jsonl.gz", "rt") as stream:
    cohort = [json.loads(line) for line in stream]
cases = [
    row for kind in ("cc-date", "cc-dx")
    for row in [c for c in cohort if c["split"] == "evaluation" and c["kind"] == kind][:16]
]
assert len(cases) == len({c["patient_id"] for c in cases}) == 32

def run(shard):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    folder = Path(f"/scratch/anivarth/models/Qwen3.5-2B-{SIZE}")
    assert (folder / ".download-complete").read_text().strip() == SIZE
    assert torch.cuda.device_count() == 4
    device = torch.device(f"cuda:{shard}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.float16,
        device_map={"": shard}, attn_implementation="sdpa",
    ).eval()
    model.requires_grad_(False)
    head = model.get_output_embeddings()
    letters = [tokenizer.encode(k, add_special_tokens=False) for k in "ABCDE"]
    assert all(len(k) == 1 for k in letters)
    ids = [k[0] for k in letters]
    assert head.weight.device == device
    torch.manual_seed(403)

    @torch.no_grad()
    def encode(text):
        tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        state = model.model(**tokens, use_cache=False).last_hidden_state[0]
        return tokens.input_ids[0], state

    def chart_excerpt(chart):
        # Fixed chart-only input to the compiler and its raw-text control.
        notes = chart.split("\n\n-------------- NEW DOCUMENT --------------\n\n")
        return "\n\n".join(note[:650] for note in notes)[:5500]

    def compile_chart(text):
        begin = time.perf_counter()
        tokens, states = encode(text)
        take = torch.linspace(0, len(tokens)-2, steps=min(192, len(tokens)-1), device=device).long()
        h = states[take].float()
        target = tokens[take+1]
        base = head(states[take]).float()
        a = (torch.randn((h.shape[-1], RANK), device=device) * .01).requires_grad_()
        b = torch.zeros((RANK, base.shape[-1]), device=device, requires_grad=True)
        optimizer = torch.optim.AdamW([a, b], lr=.01)
        losses = []
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(base + (h @ a) @ b, target)
            assert loss.isfinite().item()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        loss_values = torch.stack(losses)[[0,-1]].cpu().tolist()
        return a.detach(), b.detach(), time.perf_counter() - begin, loss_values

    def ask(case, context="", weights=None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{context}\n{case['question']}\n{case['options']}\nAnswer with the letter only."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        _, state = encode(text)
        logits = head(state[-1])[ids].float()
        if weights is not None:
            a, b = weights
            logits = logits + (state[-1].float() @ a) @ b[:, ids]
        assert logits.isfinite().all().item()
        return "ABCDE"[int(logits.argmax().item())]

    with Path(f"adapter-{shard}.jsonl").open("w") as stream:
        for index in range(shard, len(cases), 4):
            case = cases[index]
            text = chart_excerpt(case["documents"])
            other = chart_excerpt(cases[(index + 1) % len(cases)]["documents"])
            a, b, seconds, losses = compile_chart(text)
            correct_adapter = ask(case, weights=(a,b))
            payload = 2 * (a.numel() + b.numel())
            del a, b
            wa, wb, _, _ = compile_chart(other)
            wrong_adapter = ask(case, weights=(wa,wb))
            del wa, wb
            row = {
                "id": case["id"], "kind": case["kind"], "rank": RANK,
                "compile_seconds": seconds, "loss_start_end": losses,
                "fp16_adapter_bytes": payload, "text_bytes": len(text.encode()),
                "answers": {"closed_book": ask(case), "raw_same_text": ask(case,text),
                            "chart_adapter": correct_adapter, "wrong_chart_adapter": wrong_adapter},
            }
            print(json.dumps(row), file=stream, flush=True)
            print(json.dumps({"shard":shard,"completed":index,"losses":losses}),flush=True)

def evaluate():
    rows = [json.loads(line) for shard in range(4)
            for line in Path(f"adapter-{shard}.jsonl").read_text().splitlines()]
    by_id = {row["id"]:row for row in rows}
    assert len(rows) == len(by_id) == len(cases) and set(by_id)=={c["id"] for c in cases}
    rows = [by_id[c["id"]] for c in cases]
    gold = np.asarray([next(o[0] for o in c["options"].splitlines() if o[3:]==c["correct"])
                       for c in cases])
    draws = np.random.default_rng(403).integers(0,len(cases),size=(5000,len(cases)))
    for arm in rows[0]["answers"]:
        correct = np.asarray([r["answers"][arm] for r in rows]) == gold
        if arm == "closed_book":
            baseline = correct
        delta = correct.astype(float)-baseline
        print(json.dumps({"arm":arm,"items":len(cases),"accuracy":correct.mean(),
                          "gain_vs_closed_book":delta.mean(),
                          "paired_95ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}),flush=True)
    print(json.dumps({key:float(np.mean([row[key] for row in rows])) for key in
                      ("compile_seconds","fp16_adapter_bytes","text_bytes")}),flush=True)

if sys.argv[1] == "evaluate":
    evaluate()
else:
    run(int(sys.argv[1]))

import json
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ROOT = Path("/scratch/anivarth/models")
MODELS = {
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}

size = sys.argv[1]
revision = MODELS[size]
path = MODEL_ROOT / f"Qwen3.5-{size}-{revision}"
assert (path / ".download-complete").read_text().strip() == revision
assert torch.cuda.device_count() == 4
print(json.dumps({"model": size, "revision": revision, "torch": torch.__version__,
                  "transformers": transformers.__version__}), flush=True)
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    path, local_files_only=True, dtype=torch.float16, device_map="balanced",
    max_memory={i: "9GiB" for i in range(4)}, attn_implementation="sdpa",
).eval()
devices = {p.device.index for p in model.parameters()}
assert None not in devices and (size != "9B" or devices == set(range(4))), devices
ids = [tokenizer.encode(label, add_special_tokens=False) for label in "ABCD"]
assert all(len(row) == 1 for row in ids), ids
label_ids = [row[0] for row in ids]
for filler_count in (0, 100, 500):
    chart = "No additional observations were recorded. " * filler_count
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{chart}The record says the visit was on Monday. "
          "Which day was the visit? A. Monday B. Tuesday C. Thursday D. Sunday. "
          "Reply with the letter only."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        model.get_input_embeddings().weight.device
    )
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    scores = []
    with torch.inference_mode():
        for _ in range(2):
            begin = time.perf_counter()
            output = model(**inputs, logits_to_keep=1, use_cache=False)
            logits = output.logits[0, -1, label_ids].float().cpu()
            assert torch.isfinite(logits).all(), logits
            scores.append(logits)
    torch.testing.assert_close(*scores, rtol=0, atol=1e-3)
    print(json.dumps({"model": size, "input_tokens": inputs.input_ids.shape[-1],
                      "prediction": "ABCD"[scores[0].argmax().item()],
                      "warm_seconds": time.perf_counter() - begin,
                      "peak_bytes": {i: torch.cuda.max_memory_reserved(i) for i in devices}}),
          flush=True)

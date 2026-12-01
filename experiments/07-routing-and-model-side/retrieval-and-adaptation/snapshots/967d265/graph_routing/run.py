"""Screen scoring and routing on fresh MedMCQA examples."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "tah"


def main():
    if not Path.cwd().resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError("This run must stay under ~/tah")
    if "--worker" not in sys.argv:
        env = os.environ | {"HF_HOME": str(ROOT/"hf"), "XDG_CACHE_HOME": str(ROOT/"cache"),
                            "TMPDIR": str(ROOT/"tmp"), "HF_HUB_OFFLINE": "1",
                            "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([str(ROOT/".venv-crossed/bin/python"), __file__, "--worker"], env=env, check=True)
        return
    import hashlib
    import shutil
    import urllib.request
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import numpy as np

    from urllib.parse import urlencode

    print(json.dumps({"ada_filesystem_free_bytes": shutil.disk_usage(ROOT).free}), flush=True)
    if shutil.which("quota"):
        try:
            subprocess.run(["quota", "-s"], check=False, timeout=5)
        except subprocess.TimeoutExpired:
            print("Quota lookup timed out", flush=True)
    directory = ROOT / "datasets" / "medmcqa"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for offset in (0, 1100, 2200, 3300):
        path = directory / f"validation-{offset}.json"
        if not path.is_file():
            query = urlencode({"dataset": "openlifescienceai/medmcqa", "config": "default",
                               "split": "validation", "offset": offset, "length": 100})
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query,
                                       timeout=45) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000 or len(json.loads(raw)["rows"]) != 100:
                raise ValueError("Unexpected validation shard")
            path.write_bytes(raw)
        raw = path.read_bytes()
        print(json.dumps({"offset": offset, "sha256": hashlib.sha256(raw).hexdigest()}), flush=True)
        rows.extend(entry["row"] for entry in json.loads(raw)["rows"])
    rows = [row for row in rows if row["choice_type"] == "single" and row["cop"] in range(4)
            and all(row.get("op" + c) for c in "abcd")]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate item identifiers")
    import random
    random.Random(312).shuffle(rows)
    split = len(rows) // 2
    gold = np.array([row["cop"] for row in rows])
    print(json.dumps({"development": [row["id"] for row in rows[:split]],
                      "evaluation": [row["id"] for row in rows[split:]],
                      "gpu": torch.cuda.get_device_name()}), flush=True)

    torch.manual_seed(291)
    choices = ("ABCD", "BCDA", "CDAB", "DABC")
    results = {}

    class Adapter(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer
            self.down = torch.nn.Linear(layer.in_features, 4, bias=False, device="cuda")
            self.up = torch.nn.Linear(4, layer.out_features, bias=False, device="cuda")
            torch.nn.init.zeros_(self.up.weight)

        def forward(self, x):
            return self.layer(x) + (self.up(self.down(x.float())) * 2).to(x.dtype)

    for size in ("1.5B", "3B"):
        ident = f"Qwen/Qwen2.5-{size}-Instruct"
        tok = AutoTokenizer.from_pretrained(ident, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            ident, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
        model.requires_grad_(False)
        ids = [tok.encode(" " + char, add_special_tokens=False) for char in "ABCD"]
        if any(len(label) != 1 for label in ids):
            raise ValueError("Expected single-token labels")
        ids = [label[0] for label in ids]

        def score(index, order):
            row = rows[index]
            options = "\n".join(f"{label}: {row['op' + option.lower()]}"
                                 for label, option in zip("ABCD", order))
            prompt = row["question"] + "\n" + options + "\nChoose the correct option A-D."
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
            return model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()

        def evaluate(name):
            model.eval()
            with torch.inference_mode():
                right = [int(score(index, "ABCD").argmax()) == gold[index]
                         for index in range(split, len(rows))]
            results[name] = np.array(right, dtype=int)
            print(json.dumps({"arm": name, "accuracy": float(results[name].mean())}), flush=True)

        evaluate("frozen_" + size)
        if size == "1.5B":
            for layer in model.model.layers:
                layer.self_attn.q_proj = Adapter(layer.self_attn.q_proj)
                layer.self_attn.v_proj = Adapter(layer.self_attn.v_proj)
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=2e-4)
            model.train()
            training = list(range(min(64, split)))
            for epoch in range(2):
                random.Random(930 + epoch).shuffle(training)
                losses = []
                for position, index in enumerate(training):
                    order = choices[(position + epoch) % len(choices)]
                    label = order.index("ABCD"[gold[index]])
                    logits = score(index, order)
                    loss = torch.nn.functional.cross_entropy(
                        logits.unsqueeze(0), torch.tensor([label], device=logits.device))
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite adapter training loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                print(json.dumps({"epoch": epoch + 1, "mean_loss": float(np.mean(losses)),
                                  "train_items": len(training),
                                  "adapter_parameters": sum(p.numel() for p in parameters)}), flush=True)
            evaluate("adapted_1.5B")
            del optimizer, parameters
        del model
        torch.cuda.empty_cache()
    for baseline in ("frozen_1.5B", "frozen_3B"):
        delta = results["adapted_1.5B"] - results[baseline]
        rng = np.random.default_rng(762)
        ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [.025, .975])
        print(json.dumps({"baseline": baseline, "gain": float(delta.mean()),
                          "paired_95ci": ci.tolist()}), flush=True)


if __name__ == "__main__":
    main()

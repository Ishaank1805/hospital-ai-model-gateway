"""Compare medical specialist checkpoints cached in Ada home."""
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
                            "TMPDIR": str(ROOT/"tmp"), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_XET": "1",
                            "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([str(ROOT/".venv-crossed/bin/python"), __file__, "--worker"], env=env, check=True)
        return
    import hashlib
    import time
    import shutil
    import urllib.request
    import torch
    from huggingface_hub import snapshot_download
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
    for offset in (400, 1000, 1500, 2000, 2600, 3100, 3700):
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
    gold = np.array([row["cop"] for row in rows])
    source = "e55e55b3-7c38-4ec8-a125-b76fade8290a"
    artifact, = (ROOT / "engine/runs" / source).rglob("probe-data.npz")
    with np.load(artifact) as saved:
        n = int(saved["split"])
        train = saved["early"][:n].astype(np.float64)
        labels = saved["error"][:n].astype(np.float64)
    mean, scale = train.mean(0), np.maximum(train.std(0), .01)
    x = (train - mean) / scale
    intercept = labels.mean()
    dual = np.linalg.solve(x @ x.T / x.shape[1] + np.eye(n), labels - intercept)
    weight = (x.T @ dual / x.shape[1]) / scale
    offset = intercept - mean @ weight
    threshold = float(np.quantile(train @ weight + offset, .75))
    print(json.dumps({"source": source, "train": n, "test": len(rows), "threshold": threshold,
                      "items": [row["id"] for row in rows], "gpu": torch.cuda.get_device_name()}), flush=True)

    class SwitchModel(Exception):
        pass

    probe = torch.tensor(weight, device="cuda", dtype=torch.float32)
    models = {"MedWiki": "443ca866ff871a46e894bbc6f3f7ec2c76ce3ac5",
              "Instruct": "8a52461577949784b8c447d557fa6b98a7d272df"}
    routed_seconds, base_seconds, alternative_seconds = [], [], []
    base_answers, early_answers, alternative_answers, margins = [], [], [], []
    for name, revision in models.items():
        checkpoint = snapshot_download("microsoft/MediPhi-" + name, revision=revision,
                                       cache_dir=ROOT / "hf/hub", local_files_only=True)
        tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation="eager").eval().to("cuda")
        ids = [tok.encode(" " + char, add_special_tokens=False) for char in "ABCD"]
        if any(len(label) != 1 for label in ids):
            ids = [tok.encode(char, add_special_tokens=False) for char in "ABCD"]
        if any(len(label) != 1 for label in ids):
            raise ValueError("Expected single-token labels")
        label_ids = [label[0] for label in ids]
        layer = len(model.model.layers) // 3

        def stop_if_uncertain(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if float(hidden[0, -1].float() @ probe + offset) >= threshold:
                raise SwitchModel

        def forward(inputs, early=False):
            hook = model.model.layers[layer - 1].register_forward_hook(stop_if_uncertain) if early else None
            torch.cuda.synchronize()
            start = time.perf_counter()
            answer, margin = None, None
            try:
                hidden = model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
                top = model.lm_head(hidden)[label_ids].float().topk(2)
                answer = int(top.indices[0])
                margin = float(top.values[0] - top.values[1])
            except SwitchModel:
                pass
            finally:
                if hook is not None:
                    hook.remove()
            torch.cuda.synchronize()
            return answer, margin, time.perf_counter() - start

        with torch.inference_mode():
            for index, row in enumerate(rows):
                options = "\n".join(f"{label}: {row['op' + label.lower()]}" for label in "ABCD")
                prompt = row["question"] + "\n" + options + "\nChoose the correct option A-D."
                chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                               tokenize=False, add_generation_prompt=True)
                inputs = tok(chat + "Answer:", return_tensors="pt").to("cuda")
                if index == 0:
                    forward(inputs)
                    if name == "MedWiki":
                        forward(inputs, early=True)
                if name == "MedWiki":
                    if index % 2:
                        early = forward(inputs, early=True)
                        full = forward(inputs)
                    else:
                        full = forward(inputs)
                        early = forward(inputs, early=True)
                    answer, margin, seconds = full
                    observed, _, routed = early
                    if observed is not None and observed != answer:
                        raise ValueError("Continued path changed the fixed model's answer")
                    early_answers.append(observed)
                    base_answers.append(answer)
                    margins.append(margin)
                    base_seconds.append(seconds)
                    routed_seconds.append(routed)
                else:
                    answer, _, seconds = forward(inputs)
                    alternative_answers.append(answer)
                    alternative_seconds.append(seconds)
                if (index + 1) % 100 == 0:
                    print(json.dumps({"model": name, "evaluated": index + 1}), flush=True)
        del model
        torch.cuda.empty_cache()

    switch = np.array([answer is None for answer in early_answers])
    base = (np.array(base_answers) == gold).astype(int)
    alternative = (np.array(alternative_answers) == gold).astype(int)
    count = int(switch.sum())
    confidence = np.argsort(margins, kind="stable")[:count]
    random_cases = np.random.default_rng(391).choice(len(base), count, replace=False)
    outcomes = {"fixed_medwiki": base, "fixed_instruct": alternative,
                "early_probe": np.where(switch, alternative, base)}
    for arm, positions in (("confidence", confidence), ("random", random_cases)):
        routed = base.copy()
        routed[positions] = alternative[positions]
        outcomes[arm] = routed
    base_time = np.array(base_seconds)
    early_time = np.array(routed_seconds)
    alt_time = np.array(alternative_seconds)
    print(json.dumps({"cases": len(base), "switches": count, "probe_layer": layer,
                      "base_seconds": float(base_time.mean()),
                      "early_conditional_base_seconds": float(early_time.mean()),
                      "early_plus_selected_specialist_seconds": float((early_time + switch * alt_time).mean()),
                      "confidence_plus_selected_specialist_seconds": float(
                          (base_time.sum() + alt_time[confidence].sum()) / len(base)),
                      "timing": "warm per-model forwards, excludes loading, tokenization and switching overhead"}), flush=True)
    for arm, values in outcomes.items():
        summary = {"arm": arm, "accuracy": float(values.mean())}
        for reference in ("fixed_medwiki", "fixed_instruct", "confidence", "random"):
            delta = values - outcomes[reference]
            rng = np.random.default_rng(762)
            ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(1), [.025, .975])
            summary["versus_" + reference] = {"gain": float(delta.mean()), "paired_95ci": ci.tolist()}
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

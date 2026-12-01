"""Compare worker reward supervision on saved medical probe activations."""
import json
import subprocess
import sys
from pathlib import Path

root = Path.home() / "tah"
if not Path.cwd().resolve().is_relative_to(root.resolve()):
    raise RuntimeError("Expected Ada project directory")
if "--worker" not in sys.argv:
    subprocess.run([str(root / ".venv-crossed/bin/python"), "-B", __file__, "--worker"], check=True)
    sys.exit(0)

import numpy as np
import torch

source = "e55e55b3-7c38-4ec8-a125-b76fade8290a"
file, = (root / "engine/runs" / source).rglob("probe-data.npz")
with np.load(file) as saved:
    n = int(saved["split"])
    early = saved["early"].astype(np.float64)
    base = 1 - saved["error"]
    outcomes = np.column_stack((base, base[:, None] + saved["targets"]))
names = ("MedWiki", "Qwen1.5B", "Qwen3B", "Instruct")
fixed = int(outcomes[:n].mean(0).argmax())
x = (early - early[:n].mean(0)) / np.maximum(early[:n].std(0), .01)
train, test = x[:n], x[n:]
torch.set_num_threads(2)
torch.manual_seed(71)
train_t = torch.tensor(train, dtype=torch.float32)
test_t = torch.tensor(test, dtype=torch.float32)
rewards = torch.tensor(outcomes[:n], dtype=torch.float32)
head = torch.nn.Linear(x.shape[1], len(names))
torch.nn.init.zeros_(head.weight)
torch.nn.init.zeros_(head.bias)
optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.1)
soft = (rewards / .5).softmax(-1)
for _ in range(100):
    optimizer.zero_grad()
    loss = -(soft * head(train_t).log_softmax(-1)).sum(-1).mean() + .1 * head.weight.square().sum()
    loss.backward()
    optimizer.step()
with torch.no_grad():
    soft_choice = head(test_t).argmax(1).numpy()

width = train.shape[1]
centered = outcomes[:n] - outcomes[:n].mean(0)
ridge = outcomes[:n].mean(0) + (test @ train.T / width) @ np.linalg.solve(
    train @ train.T / width + np.eye(n), centered)
gold = outcomes[n:]
reference = gold[:, fixed]
policies = {"fixed": np.full(len(test), fixed), "soft_reward": soft_choice,
            "ridge_reward": ridge.argmax(1), "oracle": gold.argmax(1)}
print(json.dumps({"source": source, "training": n, "evaluation": len(test), "fixed": names[fixed],
                  "workers": names, "worker_calls_per_item": 1, "timing": "offline replay"}), flush=True)
for policy, choice in policies.items():
    answers = gold[np.arange(len(test)), choice]
    delta = answers - reference
    rng = np.random.default_rng(762)
    ci = np.quantile(rng.choice(delta, size=(4000, len(delta))).mean(1), [.025, .975])
    print(json.dumps({"policy": policy, "accuracy": float(answers.mean()),
                      "gain_vs_fixed": float(delta.mean()), "paired_95ci": ci.tolist(),
                      "worker_counts": dict(zip(names, np.bincount(choice, minlength=len(names)).tolist()))}),
          flush=True)

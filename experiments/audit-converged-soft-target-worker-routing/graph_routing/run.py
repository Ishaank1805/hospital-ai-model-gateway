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
def standardize(fit, query):
    mean = fit.mean(0)
    scale = np.maximum(fit.std(0), .01)
    return (fit - mean) / scale, (query - mean) / scale


def soft_route(fit, labels, query, penalty):
    fit, query = standardize(fit, query)
    fit = torch.as_tensor(fit)
    target = (torch.as_tensor(labels, dtype=fit.dtype) / .5).softmax(dim=-1)
    head = torch.nn.Linear(fit.shape[1], len(names), dtype=fit.dtype)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=300, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-12)

    def objective():
        optimizer.zero_grad()
        loss = -(target * head(fit).log_softmax(-1)).sum(-1).mean()
        loss = loss + penalty * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    loss = float(objective().detach())
    gradient = max(float(p.grad.abs().max()) for p in head.parameters())
    with torch.no_grad():
        choice = head(torch.as_tensor(query)).argmax(1).numpy()
    return choice, loss, gradient


torch.set_num_threads(2)
folds = np.array_split(np.random.default_rng(71).permutation(n), 5)
validation = {}
for penalty in (.001, .01, .1, 1.):
    total_correct = 0
    for holdout in folds:
        fit = np.setdiff1d(np.arange(n), holdout)
        choice, _, _ = soft_route(early[fit], outcomes[fit], early[holdout], penalty)
        total_correct += outcomes[holdout, choice].sum()
    validation[penalty] = float(total_correct / n)
penalty = max(validation, key=lambda value: (validation[value], value))
soft_choice, loss, gradient = soft_route(early[:n], outcomes[:n], early[n:], penalty)
print(json.dumps({"selected_penalty": penalty, "cv_accuracy": validation,
                  "objective": loss, "gradient_max": gradient}), flush=True)
train, test = standardize(early[:n], early[n:])

width = train.shape[1]
centered = outcomes[:n] - outcomes[:n].mean(0)
ridge = outcomes[:n].mean(0) + (test @ train.T / width) @ np.linalg.solve(
    train @ train.T / width + np.eye(n), centered)
gold = outcomes[n:]
reference = gold[:, fixed]
policies = {"fixed": np.full(len(test), fixed), "soft_reward": soft_choice,
            "ridge_reward": ridge.argmax(1), "oracle": gold.argmax(1)}
np.savez_compressed("worker-routing-predictions.npz", outcomes=gold, **policies)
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

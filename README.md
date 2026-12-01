# Medical reasoning budgets

How much reasoning small medical models should spend: rationale and reasoning token budgets for MediPhi and Qwen, answer revision during reasoning, recoverable errors, and test-time reasoning.

This branch is part of the Hospital Model Router project. The final papers, presentation and the experiments behind them are on `main`; this branch keeps exploratory work in one research direction that is not part of the final results.

Each folder under `experiments/` is a complete snapshot of one experiment (13 in total): its code, configuration, pre-registration and saved results, exactly as run. Setup, models and data are described in `REPLICATION.md` on `main`.

## Experiments

- `experiments/allocate-medical-reasoning-by-predicted-benefit`
- `experiments/audit-medical-rationale-token-budgets`
- `experiments/audit-pubmedqa-answer-casing-and-numerical`
- `experiments/compare-swapped-mediphi-budgets-on-held-out`
- `experiments/confirm-fixed-mediphi-reasoning-budgets-on`
- `experiments/confirm-qwen-short-reasoning-on-fresh-medmcqa`
- `experiments/continue-medical-reasoning-after-answer-changes`
- `experiments/cross-fit-model-specific-rationale-budgets`
- `experiments/measure-recoverable-errors-from-medical`
- `experiments/retain-or-revise-medical-answers-at-fixed`
- `experiments/test-long-mediphi-budgets-on-held-out-questions`
- `experiments/test-mediphi-rationale-under-shuffled-answer`
- `experiments/test-time-reasoning`

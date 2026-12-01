# Evidence escalation and verification

How much and which chart evidence an external verifier needs: compact evidence packing, ranked chart evidence, passage packing at fixed byte budgets, verifier headroom and agreement prediction, batched consultation, answer-choice cues, and a per-chart LoRA.

This branch is part of the Hospital Model Router project. The final papers, presentation and the experiments behind them are on `main`; this branch keeps exploratory work in one research direction that is not part of the final results.

Each folder under `experiments/` is a complete snapshot of one experiment (32 in total): its code, configuration, pre-registration and saved results, exactly as run. Setup, models and data are described in `REPLICATION.md` on `main`.

## Experiments

- `experiments/audit-evidence-availability-on-consultation`
- `experiments/audit-evidence-coverage-behind-compact-cloud`
- `experiments/audit-evidence-preservation-with-boundary-aware`
- `experiments/audit-longhealth-graph-evidence-and-node`
- `experiments/audit-longhealth-retrieval-factorial`
- `experiments/calibrate-when-compact-cloud-review-should`
- `experiments/compare-annotated-evidence-in-saved-bm25-and`
- `experiments/compare-bm25-passage-packing-at-fixed-chart`
- `experiments/compare-boundary-aware-compact-evidence-packing`
- `experiments/confirm-answer-choice-retrieval-on-remaining`
- `experiments/confirm-compact-evidence-on-remaining`
- `experiments/cross-fit-compact-review-gain-probes-by-patient`
- `experiments/distill-ranked-verifier-into-a-low-rank-edge`
- `experiments/give-the-edge-model-ranked-evidence-under-the`
- `experiments/ground-follow-up-questions-in-the-existing`
- `experiments/measure-compact-verifier-accuracy-across`
- `experiments/measure-verifier-headroom-with-annotated`
- `experiments/predict-verifier-agreement-and-rescue-from-edge`
- `experiments/program-a-temporary-per-chart-lora-with-note`
- `experiments/qwen-2b-and-9b-paired-verifier-smoke-pilot`
- `experiments/rank-chart-evidence-before-capped-verifier`
- `experiments/recover-clinical-evidence-without-answer`
- `experiments/replace-full-chart-escalation-with-batched`
- `experiments/replay-option-cues-under-the-frozen-edge-gate`
- `experiments/replay-ranked-evidence-and-bypass-weak-verifier`
- `experiments/spend-the-evidence-budget-only-on-cloud-calls`
- `experiments/test-adaptive-compact-payload-sizes-under`
- `experiments/test-answer-choice-cues-for-compact-chart`
- `experiments/test-neighboring-passages-at-fixed-chart-bytes`
- `experiments/test-passage-packing-at-matched-single-note`
- `experiments/test-whether-compact-review-depends-on-question`
- `experiments/transfer-compact-evidence-packing-to-synthetic`

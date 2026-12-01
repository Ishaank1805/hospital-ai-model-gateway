# Routing and cost

Whether to route questions between models: disagreement-based and ranked routing, soft-target worker routing, routing cost curves, transfer to LongHealth and MedMCQA, multimodal tool routing, and a routing literature review.

This branch is part of the Hospital Model Router project. The final papers, presentation and the experiments behind them are on `main`; this branch keeps exploratory work in one research direction that is not part of the final results.

Each folder under `experiments/` is a complete snapshot of one experiment (15 in total): its code, configuration, pre-registration and saved results, exactly as run. Setup, models and data are described in `REPLICATION.md` on `main`.

## Experiments

- `experiments/account-for-the-observable-routing-decision`
- `experiments/adjudicate-clinical-reader-disagreements-using`
- `experiments/audit-converged-soft-target-worker-routing`
- `experiments/clinical-disagreement-as-a-selective-answering`
- `experiments/compare-shared-and-separate-routing-and`
- `experiments/count-all-calls-in-clinical-routing-cost-curves`
- `experiments/match-clinical-disagreement-gates-on-specialist`
- `experiments/measure-clinical-cascade-forward-costs-on-ada`
- `experiments/multimodal-tool-routing`
- `experiments/pilot-chart-free-batched-disagreement`
- `experiments/route-after-ranked-edge-evidence`
- `experiments/test-ranked-routing-transfer-to-longhealth`
- `experiments/transfer-selective-disagreement-routing-to`
- `experiments/validate-compact-router-on-remaining-longhealth`
- `experiments/validate-ranked-routing-on-unused-pilot`
- `literature/routing-review`

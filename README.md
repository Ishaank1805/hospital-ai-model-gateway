# Temporal disclosure and leakage

What dates and timelines reveal across a patient's session: date and provider masking, indirect timeline cues, cumulative temporal leakage bounds, disclosure filters and ledgers, session caps, and longitudinal attacks across escalation policies.

This branch is part of the Hospital Model Router project. The final papers, presentation and the experiments behind them are on `main`; this branch keeps exploratory work in one research direction that is not part of the final results.

Each folder under `experiments/` is a complete snapshot of one experiment (23 in total): its code, configuration, pre-registration and saved results, exactly as run. Setup, models and data are described in `REPLICATION.md` on `main`.

## Experiments

- `experiments/attribute-synthetic-leakage-with-within-fold`
- `experiments/audit-indirect-timeline-cues-after-date-masking`
- `experiments/audit-repeated-date-disclosure-across-synthetic`
- `experiments/back-off-to-one-note-under-tight-session-caps`
- `experiments/bound-cumulative-temporal-leakage-without`
- `experiments/bound-synthetic-disclosure-under-unknown`
- `experiments/compare-compact-and-ranked-review-after-date`
- `experiments/compare-compact-evidence-under-a-patient`
- `experiments/disclosure-routing-pilot-checkpoint-and-runtime`
- `experiments/evaluate-masked-synthetic-transcripts-with-a`
- `experiments/longitudinal-disclosure-attack-across`
- `experiments/measure-model-utility-of-minimizing-linked`
- `experiments/measure-temporal-task-utility-under-cumulative`
- `experiments/replay-ranked-review-with-patient-session`
- `experiments/separate-transcript-formatting-from-content-in`
- `experiments/stress-test-compact-routing-across-session`
- `experiments/stress-test-disclosure-filter-under-prior`
- `experiments/stress-test-temporal-ledger-with-a-distribution`
- `experiments/suppress-redundant-date-placeholders-in-masked`
- `experiments/synthetic-longitudinal-disclosure-filter`
- `experiments/test-date-and-provider-masking-on-synthetic`
- `experiments/test-randomized-temporal-evidence-releases`
- `experiments/verify-cohort-provenance-and-confirmation`

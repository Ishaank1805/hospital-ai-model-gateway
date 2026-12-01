# On-site lookup development

The path to the final dataset-agnostic lookup on main: onset locators, encounter location, exact complaint matching, terminology expansion, 2B-guided lookup, lookup-only and hybrid escalation, and the first budget sweeps.

This branch is part of the Hospital Model Router project. The final papers, presentation and the experiments behind them are on `main`; this branch keeps exploratory work in one research direction that is not part of the final results.

Each folder under `experiments/` is a complete snapshot of one experiment (19 in total): its code, configuration, pre-registration and saved results, exactly as run. Setup, models and data are described in `REPLICATION.md` on `main`.

## Experiments

- `experiments/2b-guided-on-site-lookup-term-expansion-and`
- `experiments/dataset-agnostic-lookup-on-synthetic-hospital`
- `experiments/distinguish-diagnosis-documentation-from-chart`
- `experiments/exact-local-complaint-matching-after-onset`
- `experiments/held-out-end-to-end-onset-locator-vs-full`
- `experiments/held-out-scale-test-of-onset-locator-on-all`
- `experiments/hybrid-lookup-only-first-compact-view-only-on`
- `experiments/locate-diagnosing-encounter-by-problem-list`
- `experiments/locate-supporting-encounter-locally-then`
- `experiments/lookup-evidence-to-2b-and-9b-on-held-out`
- `experiments/lookup-only-cloud-requests-utility-and`
- `experiments/measure-schema-aware-local-lookup-before`
- `experiments/minimize-masked-encounter-requests-to-task`
- `experiments/privacy-utility-frontier-lookup-budget-sweep`
- `experiments/resolve-disagreements-using-local-encounter`
- `experiments/screen-local-diagnosis-evidence-by-clinical`
- `experiments/terminology-expanded-onset-locator`
- `experiments/test-2b-adjudication-with-locally-retrieved`
- `experiments/test-minimized-evidence-on-two-encounter`

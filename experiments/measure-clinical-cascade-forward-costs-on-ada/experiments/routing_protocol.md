# Confirmatory routing protocol

The first GPU pilot uses annotated evidence and a small model pair to estimate
mechanism and check throughput. Its questions are development data. Use a
separate published chart cohort for the primary evaluation. LongHealth's
remaining questions can provide a secondary check, with any patients used in
development identified. The published cohorts contain fictional charts. Use
existing questions and reference answers, and retain all source identifiers.

## Actions

Build a common short excerpt from the chart. Run one small reader and retain
its option scores. Each item then has three possible actions.

- Accept the small reader's base answer.
- Retrieve the next ranked, non-overlapping chart passage and rerun the small
  reader with the expanded excerpt.
- Send the unchanged excerpt to the larger reader.

Score all three actions offline on every item. Run the larger reader on the
expanded excerpt for a secondary interaction estimate. In the oracle
diagnostic only, select an annotation-overlapping passage and compare with
a length-matched, annotation-disjoint passage. This deliberately favors
finding the gold evidence and estimates the gain from access to it.

## Router and comparisons

Estimate each action's signed gain over accepting the small reader's answer.
Use the small reader's probability margin and entropy, and the gap between
retrieval scores for the initial and next passages. Add a provenance feature
that captures whether the additional passage comes from a different source
document. Compare with an identical router without provenance features.
Fit separate regularized linear models for the two actions. Use patient-level
splits for all fitting, threshold selection and evaluation.

At each predeclared budget point, use the same allocation of model swaps
across all policies. Because every external action sends the same bounded
base excerpt, also report actual words transmitted and check for imbalance.
Count repeat small-model calls separately and give paired policies the same
allowance for them. Compare with random quota allocation, confidence escalation,
a signed-gain escalation policy, and a retriever/reader selector based on query
and retrieval scores. Include fixed small and large reader endpoints.

## Primary measurement

Report held-out accuracy difference versus confidence escalation at prespecified
strong-reader and local reread quotas. Use patient bootstrap intervals with
paired policies and fixed held-out predictions. Report signed changes in both
directions and action overlap. Keep release model revisions, inputs, retrieval
ranks, and scored predictions with the run so the analysis can be reproduced.

Treat an improvement as supported if it replicates on unseen patients under
the same budgets. If action gains exist but predicted routing fails to exploit
them, quantify the gap and examine the intervention-specific ranking errors.

## Evaluation cohort candidates

- [ArchEHR-QA v1.4](https://doi.org/10.13026/sneb-dn55) has clinician-authored
  reference answers and sentence annotations. Access requires PhysioNet
  credentialing, training and a signed data use agreement. This study has
  not obtained those data.
- [MedAgentBench](https://www.alphaxiv.org/pdf/2501.14654) has 150 read-only
  tasks within a larger EHR agent benchmark. The read-only tasks are a
  candidate external validation of the mechanism if their reference checks
  can be reproduced on frozen chart snapshots. Their native task outcomes
  should be reported separately from multiple-choice LongHealth accuracy.
- [Synthetic Hospital](https://www.alphaxiv.org/pdf/2609.30027) offers an
  open cohort with provenance-backed structured records. Its published
  tasks focus on record reconstruction and investigation. Any transfer
  task should use existing reference labels and specify how its scoring
  differs from LongHealth.

## Fixed-quota assignment

For two intervention scores and fixed quotas, sort items by predicted repair
gain minus predicted escalation gain. An optimal assignment can place every
repair before every escalation in this order. Exchanging an inverted pair
preserves both quotas and weakly increases total predicted gain. Evaluate
each split by summing the highest repair scores on its left and the highest
escalation scores on its right, leaving the remaining items with their base
answer. The same solver can use true correctness differences to compute an
oracle under those same quotas.

## Initial held-out evaluation settings

For LongHealth development, use five deterministic patient folds and report the
pooled cross-fitted estimate. Fit both signed gains with ridge regression using
training-fold feature standardization and a fixed penalty of 10. Use separate
quotas of 25 percent each for rereading and escalation, rounded down within
each held-out fold. This operating point is an offline batch comparison. A
live gateway would need an online budget controller. Compute the main
difference against confidence escalation with identical action quotas.
For a fixed-length initial excerpt, matched escalation counts also match
disclosed chart-word volume. Report any actual word-count difference.

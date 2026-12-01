# Patient-level confirmation protocol

Status: pre-analysis design. The cohort-integrity job may read dataset metadata and reproduce previously published item IDs. It does not score a confirmation outcome. Freeze the cohort manifest, model revisions, router parameters, audit features, margins and exact analysis script before the confirmation job. Record amendments separately.

## Claim and estimand

On a patient-disjoint cohort of fixed-length linked clinical QA sessions, a persistent disclosure ledger lowers mean ten-turn unique released chart-word coverage while retaining QA utility versus a strong per-request minimizer. Use one mean per patient with equal patient weights. Count every turn, including local answers, errors and abstentions. The expected observer can associate cloud calls with a patient. Specify whether the scheduling and routing events are visible.

## Data and truth

Keep all patients used for router development, prior audits and earlier experiments out of confirmation. Build the exclusion manifest from all available upstream and local study artifacts and record unresolved provenance. Use exactly ten distinct, valid questions per patient where feasible. Include multi-encounter diagnosis, temporal relations and unanswerable controls. Treat enumerable field lookups as a separate stratum. Construct options without answer-position or answer-absence shortcuts. Independently adjudicate answer and evidence, including label-to-note disagreement. Freeze the prompt, dates, order, gold and source identities by hashes. Repeat the locked contrast on an independent cohort if available. Interpret synthetic cohorts as benchmark evidence.

## Arms and controls

Evaluate the same ordered sessions with local tools plus Qwen3.5-2B, Qwen3.5-9B with the allowed full context, the strongest tuned per-request minimizer with the same model pair, and the cumulative policy. Freeze a per-request baseline before confirmation. Compare ledger reset and persistence as an ablation. Store unique source word offsets separately from payload byte counts. For rewritten text with no recoverable source offsets, compare against a source-traceable primary baseline and report rewrite leakage with inference and volume metrics.

## Decision rule

Use paired patient-cluster bootstrap intervals with 10,000 resamples and a fixed seed. The proposed non-inferiority margin is 3 percentage points and the proposed minimum ten-turn mean word-coverage improvement is 10 percentage points. Justify both on development data and task requirements before freezing. Both one-sided 97.5% bounds must clear their respective margin. Fix sample size from independent development estimates of paired patient-level variance, target at least 95% power for each component, and require a sensitivity analysis for longer sessions and policy ordering. Do not pool questions as independent samples. If eligible patient count cannot meet the target, use a new cohort or label the result underpowered.

Report cumulative coverage and bytes, QA accuracy and calibration, transfers, latency, rescues and regressions, and abstention by answerability. Empirical privacy endpoints include hidden-attribute recovery and calibrated confidence under held-out distribution shift. Compare prior-only, question-only, routing-only, evidence-only and full-transcript views, with mismatch controls. Assess linkage only under an explicit registry threat model and with audited candidate selection. Separate confirmatory outcomes from exploratory endpoints and include the aggregate outputs, manifest and hardware and runtime metadata required to reproduce the run.

## Run integrity

Reject missing or duplicate prediction keys, silent truncation, train/test patient overlap, non-finite outputs, and phantom cloud calls in replay. Verify hashes and exact prediction-to-item joins. Independently rerun a prespecified subset and report agreement. Keep model inputs and raw records on authorized infrastructure.

## Feasibility check

With a one-sided 2.5% test and a true zero accuracy difference, a normal-approximation sensitivity calculation is
`n = ceil(((z(0.975) + z(power)) * sd_patient / 0.03)^2)`. Use 95% power for each endpoint as a conservative planning target for at least 90% joint power by the union bound. With patient-level paired standard deviations of 0.06, 0.10, 0.15, and 0.20, the accuracy endpoint alone needs approximately 52, 145, 325, and 578 independent patients. These values are sensitivity assumptions. With 17 patients, the same approximation requires a standard deviation of at most 0.0343. For the coverage endpoint replace 0.03 with the expected reduction minus the minimum meaningful reduction and use its own paired standard deviation. Final sizing must use the planned policy contrast on separate development sessions, allowance for exclusions, and simulation at the chosen cluster-bootstrap decision rule.

The first provenance check reproduced 400 and 943 prior question IDs and found 17 official held-out patients with at least five distinct encounters after 416 known study-patient exclusions. This is an eligibility upper bound under the current screen. Completing all other exclusions and validating ten suitable questions per patient can reduce it further. Independent external validation can use the credentialed EHRNote-ChatQA benchmark (https://physionet.org/content/ehrnote-chatqa/1.0.0/) after authorized access and confirmation of an approved execution environment.

# Laya Medical Minimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce complete paired base/tuned Laya minimization and downstream QA results on existing medical benchmarks.

**Architecture:** Extend existing span-preserving selection and reporting. Convert patient-separated medical supervision into Laya typed decisions and use the pinned Laya-Finetune trainer with explicit supplied splits. Execute and verify every workload through SLURM.

**Tech Stack:** Python 3.12, CUDA PyTorch, Laya, Laya-Finetune, Transformers, pytest, SLURM.

**Spec:** `docs/superpowers/specs/2026-10-15-laya-minimization-design.md`

## Global Constraints

- Work only on `anivarth/laya-minimization`; no pushes or merges.
- All executable runs, including environment verification, tests, smoke tests, inference and training, use SLURM jobs.
- Use identical candidates, tokenizer, 256-token budget and eight-sentence cap for base and tuned models.
- Never use test answers or gold spans in inference inputs, threshold selection or model selection.
- Use zamax14/Laya-Finetune at `398db7fb6e793fe9fbefd08afe89bc2e328eda77` and existing English Laya checkpoint revision `7b928d828b7b0e022f929d9bd2e44165aa270148`; verify compatibility before full runs.
- Preserve CPU safeguards for CPU execution; weights and generated training artifacts remain ignored.

## Review Focus

- Patient overlap or duplicated cases: reject before training.
- Silent sequence truncation: reject before scoring or training.
- Trainer repartitioning: retain supplied patient splits and calibration separation.
- Checkpoint/SDK mismatch: fail in smoke job, never substitute multilingual weights silently.
- Interrupted runs: retain progress, report requested/succeeded/failed counts and no false completion.

## Task 1: GPU execution and reproducible full base evaluation

**Files:** Modify `clinical_gateway/selection.py`, `clinical_gateway/benchmark_selection.py`, `clinical_gateway/benchmark_qa.py`; create `scripts/slurm/laya_job.sh`, `scripts/slurm/setup_laya.sh`, `tests/test_laya_execution.py`, `reports/laya_experiment_sources.json`.

**Interfaces:** Add `device="cpu"` to `LayaSelector.__init__`; expose `--device {cpu,cuda}` in selection and QA commands. Require SLURM allocation for experiment scripts. Reports retain existing `rows` and `summary` and add requested/success/failed counts and configuration identity.

- [ ] Write tests asserting requested CUDA device reaches mocked `laya.load`, CPU retains its guard, CUDA does not require laptop sensors, invalid scores fail, oversized sequences fail and interrupted reports never claim completion. Add a resume test that rejects configuration/hash mismatch and avoids duplicate patient/method rows.
- [ ] Submit the failing tests through `sbatch --wait scripts/slurm/laya_job.sh test`; confirm intended failures. The minimal job wrapper created for this step uses `set -euo pipefail`, persistent working directory, explicit account/partition/resources and log paths.
- [ ] Implement device forwarding and atomic report checkpoints/resume identity checks. Pin imported ishaan assets and record source commit/hash; import curated gold and hybrid splits without changing baseline artifacts.
- [ ] Submit environment setup and smoke jobs. Install into an ignored project environment; load original English weights with trainer dependencies, perform real inference and verify numerical outputs. Record GPU, driver, package versions and actual checkpoint hash. Resolve incompatibility explicitly before continuing.
- [ ] Submit regression tests through SLURM; require zero failures. Commit Task 1 code/tests/source manifest to this branch.
- [ ] Submit full base validation (300), test (300) and curated test (107). Fit threshold only on validation; retain a fixed 0.4 historical operating point as an additional comparison. Inspect scheduler exit status, cohort counts and failures before calling results complete.

## Task 2: Patient-separated medical fine-tuning

**Files:** Create `clinical_gateway/laya_training_data.py`, `scripts/prepare_laya_minimization.py`, `scripts/train_laya_medical.py`, `tasks/medical_minimization.yaml`, `tests/test_laya_training_data.py`, `tests/test_laya_training.py`.

**Interfaces:** `minimization_cases(records: list[dict]) -> list[dict]` produces Laya-Finetune `{id, group, fields, answers}` cases; `group` is patient identity. Fields are task/question/candidate; boolean answer key is `relevant`. Label positive iff at least half the candidate's nonwhitespace characters intersect gold evidence. `assert_disjoint_patients(splits: dict[str, list[dict]]) -> None` rejects overlap. Training CLI takes `--train`, `--validation`, `--base-path`, `--output`, `--seed`, `--epochs`.

- [ ] Write tests for exact positive/negative labels, partial overlaps, whitespace-only gold, malformed offsets, repeated IDs, train/test overlap and identical inference/training question serialization. Assert answer/gold fields cannot enter state.
- [ ] Submit tests through SLURM and confirm intended failures.
- [ ] Implement deterministic conversion of all 3,000 hybrid training patients. Partition the 300 validation patients deterministically into checkpoint-selection and calibration halves; preserve patient groups. Record case counts, label prevalence, hashes and exact partition IDs.
- [ ] Wrap pinned `layaft.train.rlcd.Trainer` rather than the automatic pipeline split. Use its supported full profile (four epochs, 4096 tokens per microbatch, gradient accumulation eight), seed 20260923, encoder LR 2.5e-5 and head LR 1e-4. Keep original max length; preflight serialization without truncation. Use upstream calibration on the calibration half only, save a reloadable checkpoint and training history. If no epoch improves validation, report that outcome explicitly.
- [ ] Add tests that supplied splits reach Trainer unchanged, calibration never receives training/test cases, overlength cases fail and saved configuration retains the original model family. Submit tests and a one-update CUDA smoke job; verify finite loss and weight changes.
- [ ] Commit tested implementation, then submit full training with base job dependencies. Verify completed scheduler state, training history, selected checkpoint and reload predictions.

## Task 3: Tuned evaluation and paired downstream comparison

**Files:** Create `scripts/compare_laya_minimization.py`, `tests/test_laya_comparison.py`, `reports/laya_minimization_comparison.md`; modify `README.md` with reproduction commands.

**Interfaces:** Comparison CLI accepts `--base-report`, `--tuned-report`, `--output`; reject differing patients, budgets, dataset/tokenizer hashes or task schemas. Output overall and per-task paired metrics plus failure denominators.

- [ ] Write tests for matched pairing, mismatched hashes, failed patients, duplicated patients and curated-subset labeling; submit through SLURM and confirm failures.
- [ ] Implement comparison and run tests through SLURM. Evaluate tuned checkpoint on both full held-out cohorts, with common-threshold and validation-calibrated comparisons.
- [ ] Adapt the existing local QA runner for fixed Qwen2.5-3B GPU inference; test condition/patient/settings parity and abstention behavior through SLURM. Submit matched full-note, section, base-Laya and tuned-Laya QA on all 300 selector test patients; separately report curated subset where present. Preserve original generation settings and record the exact pinned model revision.
- [ ] Verify all completed jobs with scheduler state, output manifests, expected cohort sizes, failure counts and report completeness. Record span precision/recall/F1, token reduction, latency, empty selections and QA quality. Label unavailable PubMedBERT weights as archival comparison only.
- [ ] Run final regression tests through SLURM. Commit code, measured reports and readable limitations only on this branch. Record unfinished jobs honestly if infrastructure prevents completion.

## Plan self-review

The tasks cover both full base and tuned evaluation, supplied medical supervision, split integrity, GPU execution, downstream utility and provenance. Each review-focus failure has a test above. The privacy implementation remains independent. Execute inline in this session after plan approval; subagents are optional only if explicitly selected.

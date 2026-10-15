# Laya Medical Privacy Redaction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure base and separately fine-tuned Laya redaction on existing input/output privacy and clinical preservation benchmarks.

**Architecture:** Generate profile-free candidate spans, classify them with contextual Laya decisions and mask original offsets. Train on separately generated medical PHI annotations using pinned Laya-Finetune trainer primitives and explicit patient splits. Keep benchmark cohorts untouched.

**Tech Stack:** Python 3.12, CUDA PyTorch, Laya, Laya-Finetune, Transformers, pytest, SLURM.

**Spec:** `docs/superpowers/specs/2026-10-15-laya-privacy-redaction-design.md`

## Global Constraints

- Work only on `anivarth/laya-privacy-redaction`; no pushes or merges.
- All executable runs, including dependency verification, tests, smoke inference, training and full benchmarks, use SLURM.
- Do not train on the 100 injected benchmark notes or the 36 existing controlled fixtures.
- Synthetic profiles and gold annotations never enter candidate discovery or Laya inference inputs.
- Pin Laya-Finetune `398db7fb6e793fe9fbefd08afe89bc2e328eda77`; test compatibility with original English Laya `7b928d828b7b0e022f929d9bd2e44165aa270148`.
- Base and tuned runs share task schema, candidates, context windows and frozen evaluation settings; dedicated privacy checkpoint.

## Review Focus

- Names outside regex patterns must enter candidate coverage.
- Overlapping/multitoken positives must map deterministically to original source offsets.
- Doses, blood pressure, drug names, ages and relative dates must have explicit negative examples.
- Patient, template and synthetic identity leakage must be rejected before training.
- Silver labels must never produce exhaustive precision/F1, and partial jobs must remain incomplete.

## Task 1: Profile-free candidate redaction and base benchmark

**Files:** Create `clinical_gateway/laya_privacy.py`, `tasks/medical_privacy.yaml`, `scripts/slurm/laya_privacy_job.sh`, `scripts/slurm/setup_laya.sh`, `tests/test_laya_privacy.py`; modify `clinical_gateway/privacy.py`, `clinical_gateway/benchmark_privacy.py`.

**Interfaces:** `candidate_spans(text: str, max_words: int = 4) -> list[Span]` enumerates one-to-four contiguous lexical-token candidates within sentences, retaining exact offsets and including names without titles. `LayaPrivacy.redact(text, profile=None) -> PrivacyResult` ignores profiles. Constructor takes model path, device and threshold. Context is bounded to 32 lexical tokens on each side and verified against serialized model length. Typed decision uses PHI category choices PERSON/MRN/PHONE/LOCATION/NONE; classification confidence and validation thresholds control masking. Store candidate coverage diagnostics separately from inference state.

- [ ] Write tests for an untitled unknown name, multiline/multitoken names, numbers, whitespace/Unicode offsets, candidate overlap, empty text without inference, profile independence, invalid probabilities and oversized serialization. Explicitly assert clinical text outside predicted spans is unchanged.
- [ ] Create minimal SLURM wrapper and submit failing tests; confirm expected failures. Use persistent worktree, explicit resources, `set -euo pipefail` and per-job logs.
- [ ] Implement bounded candidate enumeration and local contextual classification. Deduplicate positive intervals deterministically by confidence then length, merge overlapping redaction coverage and retain predicted category metadata. Never restore raw text on inference failure. Expose `--laya-path`, `--device`, `--threshold` and method `laya` in privacy benchmark.
- [ ] Add report progress, failures and requested/succeeded counts; tests verify incomplete jobs cannot set complete and silver precision/F1 remain null. Record model/schema/source/dataset hashes and preserve existing benchmark behavior.
- [ ] Submit dependency/inference smoke job, then regression tests through SLURM. Verify original English weights load with pinned trainer dependencies. Commit tested implementation and pin ishaan benchmark provenance.
- [ ] Submit base Laya benchmark on all 100 injected notes and all 36 fixtures. Report candidate coverage and end-to-end misses; do not reduce cohorts or candidate enumeration to hide runtime. Run original and clinical Presidio comparisons on matched cohorts where available.

## Task 2: Medical PHI supervision and dedicated fine-tuning

**Files:** Create `clinical_gateway/privacy_training_data.py`, `scripts/prepare_laya_privacy.py`, `scripts/train_laya_privacy.py`, `tests/test_privacy_training_data.py`, `tests/test_privacy_training.py`.

**Interfaces:** `inject_phi(record: dict, identity: dict, template: str) -> dict` returns note plus exact PHI spans; `privacy_cases(records: list[dict]) -> list[dict]` uses the same candidates/context/task schema as inference. Training CLI takes explicit train/validation files, base path, output, seed and epochs. Cases use Laya-Finetune `{id, group, fields, answers}`; patient identity is the group.

- [ ] Write tests for exact injected source offsets, adjacent identifiers, difficult medical negatives, held-out patient exclusion, identity/template separation and deterministic seeds. Assert test profiles never seed synthetic identity pools.
- [ ] Submit failing tests through SLURM. Implement synthetic identifier injection into selector training notes, filtering any patient shared with existing privacy cohorts before generation. Use disjoint template/identity pools for validation and track counts and hashes. Include clean notes and non-PHI candidate negatives; record any negative sampling policy.
- [ ] Implement wrapper around pinned `layaft.train.rlcd.Trainer`, supplied patient-separated splits and calibration split, without teacher APIs or automatic repartitioning. Use seed 20260923, four epochs, 4096-token microbatches, gradient accumulation eight, encoder/head LR 2.5e-5/1e-4. Validate serialized lengths before training and keep original model context.
- [ ] Add tests for unchanged supplied splits, no test access during calibration, checkpoint metadata and reload behavior. Submit tests and a one-update CUDA smoke job; require finite loss and changed weights.
- [ ] Commit implementation, submit full fine-tuning and inspect scheduler exit status, logs, best validation history and checkpoint reload. If no validation improvement occurs, report this instead of presenting base weights as successfully fine-tuned.

## Task 3: Tuned privacy, output leakage and clinical utility

**Files:** Modify `clinical_gateway/benchmark_privacy_outputs.py`; create `scripts/compare_laya_privacy.py`, `scripts/evaluate_laya_privacy_utility.py`, `tests/test_laya_privacy_comparison.py`, `reports/laya_privacy_comparison.md`; update `README.md`.

**Interfaces:** Comparison CLI accepts base/tuned input reports and output reports, enforces matched patient IDs and schema/dataset/model identities, and produces separate exact/silver summaries. Utility runner uses imported pinned ishaan local summary and clinical-fact protocols; no external model judging.

- [ ] Write tests for silver metric nullability, exact precision, partial identifier exposure, medical preservation, failed-patient denominators, duplicated rows, comparison mismatch and matched generation settings. Submit through SLURM and confirm intended failures.
- [ ] Implement paired comparison and add Laya method/device/checkpoint options to output runner. Preserve privacy benchmark contract; support complete cohorts rather than default three/six-patient pilots.
- [ ] Submit full tuned input evaluation for 100 injected notes and 36 controlled fixtures, frozen candidate settings and validation-only thresholds. Run a common-threshold comparison as well where thresholds differ.
- [ ] Submit matched Qwen2.5-3B local summary evaluations across original redaction, base Laya and tuned Laya on all 100 injected notes and 36 fixtures. Record exact model revision/prompt/generation settings and reuse ishaan privacy/clinical-fact metrics with external judging disabled. Report known output leakage, dosage/negation preservation, text overlap, input/output tokens and redaction/generation latency.
- [ ] Run final regression tests through SLURM. Verify completed job states, cohort counts, hashes, explicit failures and complete reports. Document candidate recall limits, silver annotation limits and any missing baseline dependencies. Commit code and measured results only to this branch.

## Plan self-review

All spec requirements map to tasks above, including candidate recall, independent medical supervision, input/output privacy, clinical preservation, source provenance and SLURM-only workloads. Each review-focus failure has a test. Keep the minimization branch untouched; execute inline after approval unless the user explicitly selects delegation.

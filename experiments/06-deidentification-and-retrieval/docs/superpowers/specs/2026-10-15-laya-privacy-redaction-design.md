# Base and fine-tuned Laya medical privacy redaction

## Purpose and isolation

Measure whether Laya can identify and redact private identifiers while preserving clinical content, then measure improvement from dedicated fine-tuning. Work only on `anivarth/laya-privacy-redaction`, based on `origin/anivarth` at `9749092`. Preserve all existing branches and keep this checkpoint separate from minimization. No pushes or merges are requested.

## Existing project and approach

Reuse clinical_gateway PrivacyResult/Span contracts, deterministic masking, privacy evaluation and provenance reporting. Laya returns typed decisions rather than generated redacted text. Introduce a profile-free adapter that scores bounded candidate text spans with surrounding clinical context, predicts PHI categories or non-PHI, maps predictions to original offsets and masks the resulting spans. Candidate generation is independent of benchmark profiles and gold annotations. A synthetic profile may be used by the evaluator to score known identifiers, but never by the Laya adapter to discover them.

Candidate generation must consider ordinary names, numbers and text without relying exclusively on existing PHI regex matches. Use bounded word/token spans with contextual windows and explicit candidate boundaries; deduplicate overlapping positive spans deterministically. Establish span lengths and context size using training/validation only. Report candidate coverage as a separate diagnostic so candidate-generation misses remain visible in end-to-end recall. Retain original text outside redacted intervals. Score empty notes without model inference, reject truncation and invalid output, and never restore raw text after inference failure.

## Training and separation

Create exactly annotated synthetic PHI examples in medical notes from the selector training patient split. Include patients, clinicians, relatives, MRNs, phone numbers and locations, plus difficult negatives such as diagnoses, drug names, doses, blood pressure, ages and relative time expressions. Keep names, identifier values, templates and patients separated between train and validation. Do not train on the 100 injected benchmark notes or the 36 existing controlled fixtures. Check original patient IDs against both held-out benchmarks before generating examples. Keep all clinical processing local; no external LLM generation is needed.

Use zamax14/Laya-Finetune at a verified pinned revision with a compatibility check against the existing pinned Laya base checkpoint. Train a dedicated privacy checkpoint using the same task schema as base inference. Calibrate thresholds using the new validation examples only. Freeze candidate generation and evaluation settings for paired base/tuned comparisons. Save seeds, class balance, training history, configuration and checkpoint hashes. An alternative upstream trainer requires documenting compatibility findings before adoption.

## Benchmarks

Reuse the 100 injected medical notes from ishaan and the 36 exact synthetic fixtures from anivarth, pinning source commits and asset hashes. Report these cohorts separately. Injected profiles provide silver known-identifier annotations: report known PHI character recall, entity recall, residual whole identifiers and partially exposed identifiers; exhaustive precision and F1 stay null. Controlled fixtures support span precision/recall/F1, exact-entity metrics and protected-clinical-text preservation. Compare existing original redactors and clinical Presidio on matched patients where dependencies are available; report failures explicitly.

Reuse the ishaan local summary/output-privacy and clinical-fact protocols with identical Qwen2.5-3B model, prompts, settings and cohorts across original, base-Laya and tuned-Laya conditions. Preserve lexical clinical-fact metric limitations; external LLM judging is not required. Report input/output token counts, redaction overhead, downstream leakage and clinical preservation. Performance cannot be inferred from input masking alone.

## SLURM and artifacts

All executable runs, including dependency verification, tests, smoke inference, training and full benchmarks, use SLURM. Use persistent project worktrees and shared storage, dependency-linked jobs and bounded resources. Verify hardware within allocations. Record job IDs, scheduler state, environment/source/model hashes, per-patient predictions and explicit failures. Base inference, privacy fine-tuning and tuned inference must be distinguishable in every report. Persist progress so preemption cannot turn partial data into an apparently complete benchmark. Commit code, tests and measured reports only to this task branch; keep downloaded weights and large generated artifacts ignored.

## Verification and completion

Test offset preservation, overlapping/multitoken identifiers, candidate misses, unknown/profile-free names, medical false positives, empty notes, invalid scores, long input windows, split/identity separation and partial-run denominators. Use a SLURM smoke job to validate real checkpoint inference and a training update before full jobs. Completion requires actual completed base and tuned benchmarks with honest denominators, plus a readable comparison; submission alone does not establish success.

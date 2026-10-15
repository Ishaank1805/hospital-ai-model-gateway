# Full Laya medical minimization experiments

## Purpose and isolation

Complete the interrupted base Laya experiment, then determine whether medical fine-tuning improves evidence retention at comparable context budgets. Work only on `anivarth/laya-minimization`, based on `origin/anivarth` at `9749092`. Preserve main, anivarth, ishaan and the separate privacy branch. No pushes or merges are requested.

## Existing project

The clinical_gateway package supplies span contracts, extractive Laya sentence selection, lexical/full-note references, evidence metrics, provenance reports and local downstream QA. Previous work completed 30 validation patients and only three held-out patients. Its CPU-only execution and laptop thermal guard must be adapted explicitly for scheduled GPU execution; CPU safeguards remain for CPU execution. Historical PubMedBERT predictions are archival, not fresh inference.

## Data and supervision

Pin the current ishaan source commit and record imported asset hashes. Use its 3,000-patient hybrid medical training split and 300-patient hybrid validation split. Evaluate the original 300-patient held-out selector test and the 107-patient curated test separately; the latter is a subset, not an independent replication. Check patient overlap before preparing training examples. Never use test answers or gold spans in inference inputs, threshold selection or model selection.

Convert each note into source-offset sentence candidates. Inputs contain task, question and candidate sentence, matching the base selector. Labels derive from overlap with training gold evidence spans. Record the exact overlap policy, positive prevalence and sample counts. Validation selects the checkpoint and threshold; freeze settings before held-out evaluation. Use identical candidates, tokenizer, 256-token budget and eight-sentence cap for base and tuned models. Report a common-threshold comparison as well as validation-calibrated operating points where appropriate.

## Training and execution

Use zamax14/Laya-Finetune, pinned to a verified source revision, with existing medical labels rather than external LLM generation. Verify compatibility with the pinned convaiinnovations/laya base checkpoint before full training; do not silently switch model families. Fine-tune a separate minimization checkpoint and retain optimizer settings, random seed, training history, validation metrics and checkpoint hashes. Exact supported optimizer options are established from the pinned trainer during implementation.

All executable runs, including environment verification, tests, smoke tests, inference and training, use SLURM jobs. Submit to the available research GPU partition using project-relative paths and a shared persistent worktree, not /tmp. Inspect allocated hardware inside the job. Start with a smoke job, then run full base inference, training, tuned inference and downstream QA with dependencies. A queued or submitted job is not a completed result. Capture job IDs, exit states, logs and resumable per-patient outputs. Never discard failed patients from the headline denominators.

## Evaluation and artifacts

Report character-span precision, recall and F1, per-task results, common-tokenizer reduction, empty selections, budget violations, cold loading time, warm latency and scoring-token overhead. Run the existing local downstream QA protocol with the same pinned Qwen2.5-3B checkpoint and generation settings across full note, section reference, base Laya and tuned Laya. Record exact patient cohorts and report any unavailable trained PubMedBERT weights without substituting random weights. Preserve archival comparison labels.

Persist dataset/configuration hashes, source revisions, model hashes and counts in machine-readable reports, plus a concise comparison document. Missing weights, malformed offsets, truncation and incomplete decisions fail explicitly. Completion requires verified test results and completed full base/tuned reports, or explicit unfinished statuses for actual infrastructure failures; it must never imply an unfinished run succeeded.

## Verification

Exercise patient separation, label conversion, source-offset round trips, long candidates, invalid/nonfinite model scores, GPU selection and interrupted/resumed report accounting. Run existing regression tests through SLURM. Test smoke checkpoint loading and one actual backward/update step before full training.

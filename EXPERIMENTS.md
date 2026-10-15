# Laya minimization experiment

This branch extends `anivarth` (9749092). `ishaan` (fb933ed79ef6607c817cf48ae8698aafbd4f78f8) supplies newer medical hybrid supervision and curated gold evaluation. The gateway sanitizes and selects clinical evidence; Laya is a typed sentence relevance scorer, not a summarizer. The earlier experiment completed only 30 validation and three test patients.

The new experiment retains original English Laya weights, source sentence offsets, eight-sentence/256-token selection budgets and original selection metrics. It adds CUDA execution, patient-separated Laya-Finetune supervision, held-out calibration and resumable full-cohort reports. The 107 curated patients are a subset of the 300-patient test set.

All workloads run through SLURM. `scripts/slurm/setup_laya.sh` builds a local environment and retrieves pinned assets. It reuses the existing CUDA tensor libraries read-only. `minimization_smoke.sh` verifies unit tests, real inference and training update. `minimization_base.sh` evaluates full validation and both test cohorts. `minimization_tuned.sh` fine-tunes, evaluates the new checkpoint and runs paired downstream QA. Submit with `sbatch --dependency=afterok:JOB_ID --output=logs/NAME-%j.log SCRIPT` from this worktree.

A failure-containing report has `finished=true, complete=false`; checkpoint progress preserves successes and explicit failed-patient denominators. Resume validates dataset, checkpoint and configuration identity. A job submission is not a result. Actual model outcomes and measured comparisons are written under `reports/` only after jobs run.

Model revisions: original Laya `7b928d828b7b0e022f929d9bd2e44165aa270148`; Qwen2.5-3B `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Fine-tuning repository: zamax14/Laya-Finetune `398db7fb6e793fe9fbefd08afe89bc2e328eda77`. Original trained PubMedBERT weight tensors are absent from tracked baseline assets; historical comparisons remain labeled archival.

Clinical-fact evaluation is copied from the pinned ishaan evaluator with only the hosted-client import replaced by a typing alias; the evaluator is explicitly supplied an inert client and always called with `use_llm=False`. No hosted clinical inference or judging occurs. Lexical evidence, dosage and negation metrics are research proxies, not clinical validation.

Downstream inference now reproduces the pinned ishaan prompts and generation limits (100 tokens for QA, 256 for injected clinical tasks). `baselines/ishaan_downstream_metrics.py` retains the historical set-overlap metric under `ishaan_*` report names; standard Counter-based token F1 remains separate. The original deterministic identifier-presence checks are also reported, with the hosted auditor excluded. Smoke training uses multiple tiny epochs to let FP16 GradScaler settle and requires a measured weight change; full fine-tuning remains four epochs.

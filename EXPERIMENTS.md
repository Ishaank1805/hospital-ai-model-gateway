# Laya minimization experiment

This branch extends `anivarth` (9749092). `ishaan` (fb933ed79ef6607c817cf48ae8698aafbd4f78f8) supplies newer medical hybrid supervision and curated gold evaluation. The gateway sanitizes and selects clinical evidence; Laya is a typed sentence relevance scorer, not a summarizer. The earlier experiment completed only 30 validation and three test patients.

The new experiment retains original English Laya weights, source sentence offsets, eight-sentence/256-token selection budgets and original selection metrics. It adds CUDA execution, patient-separated Laya-Finetune supervision, held-out calibration and resumable full-cohort reports. The 107 curated patients are a subset of the 300-patient test set.

All workloads run through SLURM. `scripts/slurm/setup_laya.sh` builds a local environment and retrieves pinned assets. It reuses the existing CUDA tensor libraries read-only. `minimization_smoke.sh` verifies unit tests, real inference and training update. `minimization_base.sh` evaluates full validation and both test cohorts. `minimization_tuned.sh` fine-tunes, evaluates the new checkpoint and runs paired downstream QA. Submit with `sbatch --dependency=afterok:JOB_ID --output=logs/NAME-%j.log SCRIPT` from this worktree.

A failure-containing report has `finished=true, complete=false`; checkpoint progress preserves successes and explicit failed-patient denominators. Resume validates dataset, checkpoint and configuration identity. A job submission is not a result. Actual model outcomes and measured comparisons are written under `reports/` only after jobs run.

Model revisions: original Laya `7b928d828b7b0e022f929d9bd2e44165aa270148`; Qwen2.5-3B `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Fine-tuning repository: zamax14/Laya-Finetune `398db7fb6e793fe9fbefd08afe89bc2e328eda77`. Original trained PubMedBERT weight tensors are absent from tracked baseline assets; historical comparisons remain labeled archival.

Clinical-fact evaluation is copied from the pinned ishaan evaluator with only the hosted-client import replaced by a typing alias; the evaluator is explicitly supplied an inert client and always called with `use_llm=False`. No hosted clinical inference or judging occurs. Lexical evidence, dosage and negation metrics are research proxies, not clinical validation.

Downstream inference now reproduces the pinned ishaan prompts and generation limits (100 tokens for QA, 256 for injected clinical tasks). `baselines/ishaan_downstream_metrics.py` retains the historical set-overlap metric under `ishaan_*` report names; standard Counter-based token F1 remains separate. The original deterministic identifier-presence checks are also reported, with the hosted auditor excluded. Smoke training uses multiple tiny epochs to let FP16 GradScaler settle and requires a measured weight change; full fine-tuning remains four epochs.

# RAG experiments (vikesh, 2026-10)

Does retrieving textbook passages help a small local reader on medical multiple-choice questions, and can Laya,
fine-tuned on the reader's own usefulness labels, pick better passages than BM25?

## 1. MedRAG reproduction check (`reports/rag_mirage_check.md`)

MedRAG's BM25 over Textbooks + StatPearls with MedRAG's own prompts, Qwen2.5-3B, 100 questions per MIRAGE task.
Retrieval lowered average accuracy from 0.558 (no retrieval) to 0.480 at k=5 and 0.498 at k=32. Most of the MedQA
loss at k=5 was refusals: Qwen answered "None of the above" when the passages were off-target. MedMCQA was the
only task where passages helped. Code: `scripts/rag_download.py`, `rag_bm25.py`, `rag_mirage_check.py`.

## 2. Laya trained on Qwen usefulness labels (`reports/rag_laya_eval.md`)

Labels: for 5,681 MedQA train questions, BM25 top 50 each (284,050 passages), label = change in Qwen2.5-3B's
p(correct) when the passage is added. Laya fine-tuned on these with the Laya-Finetune RLCD script, then evaluated
on all 7,663 MIRAGE questions.

| No retrieval | BM25 top 5 | BM25 top 32 | MedCPT top 5 | Laya top 5 | Laya select |
|---:|---:|---:|---:|---:|---:|
| 0.537 | 0.483 | 0.512 | 0.504 | 0.458 | 0.455 |

Laya was the worst condition. Diagnosis (`reports/rag_diagnose.json`): Laya ranks held-out labels at chance (AUC
0.511), and unrelated passages from other questions are labelled useful 13% of the time against 15% for real
candidates, so the labels were mostly noise. Code: `scripts/rag_candidates.py`, `rag_label.py`, `rag_laya_data.py`,
`rag_train_laya.py`, `rag_mirage_eval.py`, `rag_diagnose.py`.

Result: negative.

## 3. Repaired prompt, stronger reader (`reports/rag_reader_fix.md`)

Was the loss in 1 and 2 a prompt artifact, and does retrieval help Qwen3.5-4B once the prompt is fixed? All 7,663
MIRAGE questions, two question orders, decision rule fixed in `scripts/rag_reader_fix_report.py` before any result.
The repaired prompt says the documents may be irrelevant and constrains output to one option letter.

Primary accuracy (MedQA, MedMCQA, MMLU-Med) against no retrieval with the same prompt (0.781):

- BM25 top 5: −0.39 points (95% CI −1.50 to +0.72). Five passages from another question: −0.43.
- Question + options as the BM25 query: +0.47. MedCPT rerank of the top 50: +0.07.
- Top 50 reranked toward the gold option (uses the answer): +0.54, so better reranking has under one point to gain.
- Query built from the gold option: +4.14; from a fixed wrong option: −3.23. The reader mostly follows whichever
  option the passages name.

Pre-registered verdict: clear negative in both question orders. Textbook RAG with a learned reranker is not worth
pursuing for this reader and corpus. Code: `scripts/rag_reader_fix.py`, `rag_query_variants.py`,
`rag_reader_fix_report.py`, `rag_reader_fix_all.sh`.

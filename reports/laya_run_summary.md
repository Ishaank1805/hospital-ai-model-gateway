# Laya minimization run

See [`laya_minimization_full_report.md`](laya_minimization_full_report.md) for the complete setup, commands, data provenance, SLURM ledger, and detailed results.

All full selection, training, and downstream evaluation jobs ran through SLURM and completed without failed cases. The pinned model is English `convaiinnovations/laya`; the finetuner is Laya-Finetune at `398db7fb6e793fe9fbefd08afe89bc2e328eda77`.

Training used 70,332 sentence decisions from 3,000 patients in `ishaan`'s `selector_train_hybrid.jsonl` (`fb933ed79ef6607c817cf48ae8698aafbd4f78f8`). Labels are derived from gold evidence spans: a sentence is relevant when at least half its non-whitespace characters overlap an evidence span. The 300-patient hybrid validation set was split by patient into 150 checkpoint-selection and 150 calibration patients (3,499 and 3,461 sentence decisions). No test labels were used for training or calibration. See `laya_experiment_sources.json` for source hashes and split counts.

Full training ran four epochs with 2,048 tokens per batch, gradient accumulation 8, and no frozen layers. Validation cross-entropy was 0.7504 before training, then 0.4551, 0.4744, 0.4876, and 0.5100. The exported checkpoint uses the best-validation epoch (epoch 1), calibrated on the separate calibration patients. Training metadata is in `laya_minimization_training_full.json`.

## Selection results

| Cohort | Model | Precision | Recall | F1 | Token reduction |
|---|---|---:|---:|---:|---:|
| 300-patient test | Base | 0.4155 | 0.6725 | 0.4870 | 64.23% |
| 300-patient test | Fine-tuned | 0.5601 | 0.7715 | 0.6051 | 67.76% |
| 107-patient curated subset | Base | 0.4791 | 0.6521 | 0.5135 | 66.47% |
| 107-patient curated subset | Fine-tuned | 0.6183 | 0.7614 | 0.6266 | 67.81% |

The curated cohort is contained in the 300-patient test set, so it is not an independent replication. The overlap labels are heuristic evidence-span labels and do not establish clinical safety.

## Downstream QA

On the 300-patient test, the original ishaan-protocol token F1 was 0.5012 for base Laya selection and 0.5071 for fine-tuned selection; entity recall was 0.5534 and 0.5719, respectively. Mean Qwen input size fell from 249 to 234 tokens. Full-note context scored 0.5289 token F1 at 533 mean input tokens. On the curated subset, token F1 was 0.5153 (base), 0.5256 (fine-tuned), and 0.5350 (full note). These are lexical benchmark measures, not clinical outcome evidence.

Machine-readable full reports: `laya_base_test_full.json`, `laya_tuned_test_full.json`, `laya_minimization_comparison.md`, `laya_downstream_qa_full.json` and their curated-cohort counterparts.

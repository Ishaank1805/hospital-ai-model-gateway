# Laya privacy redaction run

See [`laya_privacy_full_report.md`](laya_privacy_full_report.md) for the complete setup, commands, data provenance, SLURM ledger, and detailed results.

All full redaction, training, and downstream evaluation jobs ran through SLURM and completed without failed cases. The pinned model is English `convaiinnovations/laya`; the finetuner is Laya-Finetune at `398db7fb6e793fe9fbefd08afe89bc2e328eda77`.

Training used 140,400 candidate-span decisions from 2,700 `ishaan` medical training patients. Synthetic person, MRN, phone, location, and email values were inserted into notes; examples contain candidate text and nearby context, with a PHI category or NONE label. Validation and calibration each contain 7,800 decisions from separate 150-patient cohorts. Benchmark patient IDs were excluded from training. Validation cross-entropy fell from 1.8122 to 0.4880, 0.4873, 0.4871, and 0.4869 across four epochs. The final checkpoint was calibrated on the separate calibration cohort. Training metadata is in `laya_privacy_training_full.json`.

## Redaction results

| Cohort | Model | Precision | Recall | F1 | Exact-entity recall | Identifier residual rate | Clinical text preservation |
|---|---|---:|---:|---:|---:|---:|---:|
| 36 exact fixtures | Base | 0.4595 | 0.9462 | 0.5928 | 0.4435 | 0.0333 | 0.1389 |
| 36 exact fixtures | Fine-tuned | 0.9444 | 0.8881 | 0.8811 | 0.8796 | 0.1898 | 0.9444 |
| 100 injected notes | Base | N/A* | 0.6001 | N/A* | 0.1138 | 0.6007 | N/A* |
| 100 injected notes | Fine-tuned | N/A* | 0.3017 | N/A* | 0.2323 | 0.7608 | N/A* |

On exact fixtures, fine-tuning substantially improved precision, F1, exact-entity recall, and preservation of clinical text, while recall dropped and identifier residuals rose. On injected notes, fine-tuning modestly improved exact-entity recall but reduced span recall and increased residual and partial identifier rates. The injected labels are silver labels, so exhaustive precision and F1 are unavailable (*). Candidate generation covered 88.2% of injected gold entities for both models; the classifier cannot redact candidates it never receives.

## Downstream QA and privacy

On injected notes, the Qwen answer-generation benchmark's known-identifier output leak rate was 28% with base Laya redaction and 48% with fine-tuned Laya redaction; the ishaan privacy-leak metric was 25% and 46%. On the exact fixtures, the known-identifier output leak rate was 11.1% for base and 55.6% for fine-tuned redaction. Redaction metrics therefore do not by themselves guarantee that generated answers will not repeat identifiers. The profile-assisted adapter is an auxiliary comparison that uses known identity profiles, unlike the profile-free Laya models.

Machine-readable reports: `laya_privacy_base_exact_full.json`, `laya_privacy_tuned_exact_full.json`, `laya_privacy_base_injected_full.json`, `laya_privacy_tuned_injected_full.json`, `laya_privacy_exact_comparison.md`, `laya_privacy_injected_comparison.md`, and the downstream reports. These results do not establish privacy safety for deployment.

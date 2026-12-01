# Laya medical minimization: complete run record

## Objective and result

This experiment completes the previously interrupted Laya selector benchmark and tests whether medical fine-tuning can improve evidence selection at the same context budget. Laya is used as an extractive sentence relevance scorer: the adapter ranks sentences from the original note, retains them in source order, and does not rewrite clinical facts.

On all 300 held-out test patients, fine-tuning improved evidence-span F1 from **0.4870 to 0.6051**, recall from **0.6725 to 0.7715**, and common-tokenizer input reduction from **64.23% to 67.76%**. The result is promising for selection quality. On the downstream QA task, the ishaan token F1 gain was modest, and the full note still scored higher.

## Code and execution environment

- Branch: `anivarth/laya-minimization`, based on `origin/anivarth` commit `9749092019b1554ae137f9fdd2f33ff0871e865a`.
- Base selector: `convaiinnovations/laya`, revision `7b928d828b7b0e022f929d9bd2e44165aa270148`; 421M parameter English checkpoint. `model.safetensors` SHA-256: `891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c`.
- Fine-tuner: `zamax14/Laya-Finetune`, commit `398db7fb6e793fe9fbefd08afe89bc2e328eda77`. The run calls the upstream RLCD `Trainer` with explicit train/validation/calibration files; it does not use the upstream automatic split or generated teacher answers.
- Downstream generator: `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, local greedy inference, 100 new-token limit.
- Runtime: Python 3.12.4, Laya 0.3.21, PyTorch 2.11.0+cu128, Transformers 5.19.0, pytest 9.1.1. The pinned package freeze is `laya_environment.txt`. The isolated worktree environment reused the cluster's preinstalled CUDA Python packages through a read-only `.pth` file; experiment packages and editable project installs remained in this worktree.
- GPU jobs used SLURM account `research`, partition `u22`, QoS `medium`, one RTX 2080 Ti (`--constraint=2080ti --gres=gpu:1`), four CPUs and 12 GB RAM. Training/evaluation requested 24 hours; base selection requested 12 hours. Test jobs used two CPUs and 6 GB. Download and data preparation ran in SLURM jobs as well.
- Downloaded weights, generated sentence-case files, caches, and fine-tuned checkpoint tensors are ignored by Git. Their revisions and SHA-256 values are recorded in the manifests/reports. The checked-in preparation and SLURM scripts reproduce the inputs and run sequence.

## Data and labels

Training sources are from ishaan commit `fb933ed79ef6607c817cf48ae8698aafbd4f78f8`. The three imported asset hashes are recorded in `laya_experiment_sources.json`:

| Split | Source | Patients | Sentence decisions | Positive |
|---|---|---:|---:|---:|
| Train | `selector_train_hybrid.jsonl` | 3,000 | 70,332 | 9,396 |
| Checkpoint validation | first 150 patients of `selector_val_hybrid.jsonl` | 150 | 3,499 | 503 |
| Temperature calibration | other 150 validation patients | 150 | 3,461 | 472 |

The validation split was deterministically assigned by SHA-256 order of patient IDs. Patient groups are disjoint. Each note is divided into original-offset sentences. The training example contains only `task`, `question`, and `candidate`; the label is positive when at least 50% of the candidate sentence's non-whitespace characters overlap a gold evidence span. Gold answer and spans are not part of the model input. Prepared case-file SHA-256 values are in `laya_minimization_training_full.json`.

Evaluation uses `selector_val.jsonl` (300 patients) for the base model's threshold selection; `selector_test.jsonl` (300 patients, SHA-256 `96840ce02c138146631a37065486b80c083be789b3b3914cd064aa914a0f63a4`) for the held-out result; and `selector_gold_curated_test.jsonl` (107 curated patients, a subset of those 300) as a separately reported diagnostic. Fine-tuned checkpoint selection and temperature calibration use only the two patient-disjoint hybrid validation halves above. The curated cohort is not an independent replication.

## Training and inference procedure

`scripts/prepare_laya_minimization.py` imports the pinned ishaan assets, checks train/validation/test separation, converts records into typed Laya `noul` yes/no cases, and writes split counts/hashes. Token preflight rejected truncation before full training.

The full training command, run inside SLURM job `22270`, was:

```bash
.venv/bin/python scripts/train_laya_medical.py \
  --base-path "$LAYA_MODEL" --output checkpoints/laya_minimization
```

The trainer used seed `20260923`, four epochs, FP16, 2,048 tokens per microbatch, gradient accumulation 8, no frozen encoder layers, and the pinned trainer defaults of encoder LR `2.5e-5` and head LR `1e-4`. The inference context limit was set to 1,024 to match the original selection adapter; a preflight checked every serialized case for truncation. Validation cross-entropy, including initial value, was **0.7504 → 0.4551 → 0.4744 → 0.4876 → 0.5100**. Epoch 1 was retained as the best validation checkpoint. Temperature calibration used only the separate 150-patient calibration split. The fine-tuned checkpoint SHA-256 recorded by the inference manifest is `8b285154d7695a78ca36fb71c9d76b6f9550e8439cd6e41a73b4ca15d940f665`.

The base full run (job `22267`) scored all 300 validation patients, selected threshold **0.20** on validation, then evaluated all 300 test and all 107 curated patients. The tuned run used the same **0.20** selector threshold, eight-sentence cap, 256-token common-tokenizer budget and sentence candidate protocol. Every report had zero failed patients and no budget overrun. The run scripts are `scripts/slurm/minimization_base.sh` and `scripts/slurm/minimization_tuned.sh`.

The tuned job also ran the pinned local Qwen downstream protocol on the 300-patient test and 107-patient curated subset, comparing full note, section baseline, base Laya selection and tuned Laya selection with the same prompts and greedy generation settings. Metrics are offline lexical/fact checks; no hosted model or external judge was called.

The earlier PubMedBERT prediction files are archival only; trained PubMedBERT weights were unavailable, so no fresh PubMedBERT inference was included in these runs. This report's paired selection table compares the original Laya checkpoint with its medical fine-tune.

## Results

### Sentence selection

| Cohort | Model | Precision | Recall | F1 | Character reduction | Token reduction | Warm latency |
|---|---|---:|---:|---:|---:|---:|---:|
| Test (300) | Base Laya | 0.4155 | 0.6725 | 0.4870 | 64.69% | 64.23% | 959.8 ms |
| Test (300) | Fine-tuned Laya | 0.5601 | 0.7715 | 0.6051 | 67.89% | 67.76% | 942.0 ms |
| Curated subset (107) | Base Laya | 0.4791 | 0.6521 | 0.5135 | 67.03% | 66.47% | 931.7 ms |
| Curated subset (107) | Fine-tuned Laya | 0.6183 | 0.7614 | 0.6266 | 67.89% | 67.81% | 1,023.3 ms |

The baseline and tuned selector each produced one empty selection on the 300-patient test (tuned empty rate 1.0%); neither exceeded the 256-token budget. Per-task metrics and the fixed-threshold sensitivity analysis are in the machine-readable reports.

### Downstream QA

On the 300-patient test, ishaan-protocol token F1 was **0.5012** for base Laya selection, **0.5071** for fine-tuned selection, and **0.5289** for full-note context. Corresponding ishaan entity recall was **0.5534**, **0.5719**, and **0.5969**. Mean Qwen input was **249**, **234**, and **533 tokens**. On the 107-patient subset, ishaan token F1 was **0.5153** (base), **0.5256** (tuned), and **0.5350** (full note). This shows a small downstream gain from fine-tuning while retaining roughly half the full-note input length; it does not establish clinical safety.

## SLURM run ledger

| Job | Purpose | Final state / note |
|---:|---|---|
| 22219 | Initial environment and asset setup | Cancelled after dependency installation when Xet transfer stalled; asset retrieval was resumed with ranged downloads. |
| 22252 | Initial training smoke | Failed the smoke criterion because FP16 scaler skips left the tiny run without a weight update. |
| 22267 | Full base validation, threshold calibration, test and curated inference | Completed, exit 0; 300/300 validation, 300/300 test, 107/107 curated. |
| 22270 | Four-epoch fine-tuning, tuned calibration/evaluation, downstream QA and tests | Completed, exit 0; 2 h 41 min. |
| 22284 | Prepare patient-separated minimization data | Completed, exit 0. |
| 22307 | Token-length preflight | Completed, exit 0; no cases exceeded the configured sequence length. |
| 22314 | Verify/download pinned Laya weights | Completed, exit 0; model SHA verified. |
| 22343 | Corrected CUDA train/inference smoke | Completed, exit 0; real 421M model weight update verified. |
| 22351 | Pinned Qwen checkpoint ranged download and integrity check | Completed, exit 0; pinned shards verified. |
| 24195 | Final regression suite (`pytest -m 'not integration'`) | Completed, exit 0; 51 passed, 3 integration tests deselected. |

Job registry: `laya_slurm_jobs.json`. Final result files: `laya_base_*_full.json`, `laya_tuned_*_full.json`, `laya_minimization_comparison.md`, and `laya_downstream_qa*_full.json`.

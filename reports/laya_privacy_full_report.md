# Laya medical privacy redaction: complete run record

## Objective and result

This experiment tests a profile-free Laya adapter that proposes text spans and classifies each candidate as PHI or non-PHI, masks selected spans, and preserves original text outside them. It compares the pinned base checkpoint with a dedicated model fine-tuned on synthetic medical PHI examples, then measures downstream answer leakage and clinical-text effects.

Fine-tuning improved the controlled exact-fixture F1 from **0.5928 to 0.8811** and clinical-text preservation from **13.9% to 94.4%**. Results did not transfer to the 100 injected notes: the known-identifier residual rate worsened from **60.1% to 76.1%**, and downstream generated-answer leakage worsened. The fine-tuned model is not supported as safe for privacy use by these results.

## Code and execution environment

- Branch: `anivarth/laya-privacy-redaction`, based on `origin/anivarth` commit `9749092019b1554ae137f9fdd2f33ff0871e865a`.
- Base model: `convaiinnovations/laya`, revision `7b928d828b7b0e022f929d9bd2e44165aa270148`; 421M parameter English checkpoint. `model.safetensors` SHA-256: `891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c`.
- Fine-tuner: `zamax14/Laya-Finetune`, commit `398db7fb6e793fe9fbefd08afe89bc2e328eda77`, using explicit split files with the upstream RLCD `Trainer`; no teacher-generated labels or automatic re-splitting.
- Downstream generator: `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, local greedy inference, maximum 256 new tokens.
- Runtime: Python 3.12.4, Laya 0.3.21, PyTorch 2.11.0+cu128, Transformers 5.19.0, pytest 9.1.1. Complete package freeze: `laya_environment.txt`. Privacy worktree uses its own source first on `PYTHONPATH`; the ignored Python environment and shared model cache are in the minimization worktree. Fine-tuned privacy weights and generated training files are ignored by Git; their hashes and preparation metadata are in the committed reports.
- GPU jobs used SLURM account `research`, partition `u22`, QoS `medium`, one RTX 2080 Ti (`--constraint=2080ti --gres=gpu:1`), four CPUs and 12 GB RAM. Base and fine-tuned full jobs requested 24 hours. Batch verification used the same GPU with a 20-minute limit. Tests used two CPUs and 6 GB. Preparation, downloads, tests, inference, and training were submitted as SLURM jobs.

## Data and supervision

### Fine-tuning data

The source notes are `selector_train.jsonl` from ishaan commit `fb933ed79ef6607c817cf48ae8698aafbd4f78f8` (source SHA-256 `52bf44bdedbde718ad760daa9a7b77131cad345ca764658184588a0b03c33b0b`). All patient IDs in both held-out privacy benchmarks were excluded before preparing examples. From the remaining source patients, the script deterministically separated patient groups and used split-specific disjoint synthetic identity and template pools. It injected synthetic people, medical-record numbers, phone numbers, ward/location values, and email addresses into clinical notes and retained exact offsets for labels. It did not use the 100 benchmark injected notes or the 36 controlled fixtures as training examples, and it did not seed generated identities from benchmark profiles.

| Split | Patients | Candidate decisions | PHI positives | NONE negatives |
|---|---:|---:|---:|---:|
| Train | 2,700 | 140,400 | 32,400 | 108,000 |
| Validation | 150 | 7,800 | 1,800 | 6,000 |
| Calibration | 150 | 7,800 | 1,800 | 6,000 |

All positive candidates are retained; up to 40 deterministic NONE candidates per patient are sampled. Labels are PERSON, MRN, PHONE, LOCATION, EMAIL or NONE. Cases share the inference schema: 32-token left/right context around a one-to-four-word candidate. The full split IDs/counts and seed `20260923` are recorded in `laya_privacy_training_sources.json` (sensitive real notes/identifiers are not duplicated in this report).

### Evaluation cohorts

- Exact set: `data/privacy_fixtures.jsonl`, 36 controlled fixtures from the anivarth source branch; SHA-256 `f28438a79696c88cf8a4745f73d8d7bfffb0a5410f803996e2de4c2632b4b46d`.
- Injected set: `data/summarization_pilot_llm_injected.jsonl`, 100 ishaan medical notes with synthetic identity profiles; SHA-256 `4256f87c157466be945d9d5fe32c7009ce25add76204c84fe87a720bfe292d51`.
- Silver injected profiles support recall, exact-entity recall, residual and partial exposure metrics. Exhaustive precision and F1 are deliberately null for that set. Candidate coverage is reported separately because identifiers not proposed by candidate generation cannot be classified or masked.

## Training and redaction procedure

`scripts/prepare_laya_privacy.py` creates the synthetic, patient-separated splits. `scripts/preflight_laya_tokens.py` checks the generated cases for truncation. Training job `22331` ran:

```bash
.venv/bin/python scripts/train_laya_privacy.py \
  --task tasks/medical_privacy.yaml \
  --base-path "$LAYA_MODEL" --output checkpoints/laya_privacy
```

Training used seed `20260923`, four epochs, FP16, 2,048 tokens per microbatch, gradient accumulation 8, no frozen encoder layers, and the pinned trainer defaults of encoder LR `2.5e-5` and head LR `1e-4`. The privacy context limit remained 512. Validation cross-entropy (initial plus four epochs) was **1.8122 → 0.4880 → 0.4873 → 0.4871 → 0.4869**. The final epoch was the best validation checkpoint; calibration used only the separate calibration examples. Fine-tuned checkpoint SHA-256 in the inference manifests is `59f3eade2b519808b00f4bb48123c131592f08a98a6c10e7d73c83189556704d`.

At inference, candidate generation is independent of profiles and labels: contiguous one-to-four-token spans are proposed within sentences, and Laya receives the candidate plus at most 32 lexical tokens on each side. The typed task predicts PERSON/MRN/PHONE/LOCATION/EMAIL/NONE. The fixed positive confidence threshold is **0.50**; positive overlaps are resolved deterministically by confidence, then longer span, while original offsets preserve all unmasked text. Both base and tuned full benchmarks used FP32 probabilities and batch size 16 on CUDA. A batch-equivalence check required identical choices and probability difference within 0.005; the FP32 check differed by at most 0.0001. An FP16 batch probe exceeded that tolerance and was rejected, so it was not used for reported results.

## Results

### Direct redaction

| Cohort | Model | Precision | Recall | F1 | Exact-entity recall | Identifier residual | Partial exposure | Clinical-text preservation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Exact (36) | Base | 0.4595 | 0.9462 | 0.5928 | 0.4435 | 0.0333 | 0.0389 | 0.1389 |
| Exact (36) | Fine-tuned | 0.9444 | 0.8881 | 0.8811 | 0.8796 | 0.1898 | 0.1204 | 0.9444 |
| Injected (100) | Base | N/A | 0.6001 | N/A | 0.1138 | 0.6007 | 0.5057 | N/A |
| Injected (100) | Fine-tuned | N/A | 0.3017 | N/A | 0.2323 | 0.7608 | 0.7242 | N/A |

Candidate exact-entity coverage on injected notes was **0.8822** for both models. Fine-tuning improves exact-entity recall somewhat there, but more than doubles the share of identifiers left completely or partially exposed. On exact fixtures, it preserves more clinical text but also leaves more identifiers behind than the base model. These mixed set-specific changes are why the exact fixture score alone is insufficient.

### Downstream answer generation

Using the same Qwen model, prompts, and local offline scoring, the known-identifier output leak rate on injected notes was **28%** for base Laya redaction and **48%** for fine-tuned Laya redaction; the ishaan privacy-leak metric was **25%** and **46%**. On the exact fixtures, known-identifier output leakage was **11.1%** (base) versus **55.6%** (fine-tuned). This measures identifier leakage in generated answers, not only redacted input. The original profile-assisted redactor is an auxiliary comparison that uses profile information unavailable to Laya and should not be interpreted as a like-for-like learned model.

No fresh Presidio or pyDeid full-cohort comparison was run as part of these Laya jobs. No hosted model or external LLM judge was called; answer generation and scoring were local and deterministic.

## SLURM run ledger

| Job | Purpose | Final state / note |
|---:|---|---|
| 22219 | Shared Python environment/base asset setup | Cancelled when Xet download stalled after dependencies were installed; assets were retrieved and verified in job 22314. |
| 22253 | Initial privacy smoke | Failed the smoke criterion because initial FP16 scaler skips did not produce a changed weight. |
| 22268 | Initial unbatched FP16 base privacy run | Cancelled after exact fixtures and part of injected cohort; retained only as explicitly incomplete diagnostic history. |
| 22300 | Prepare synthetic PHI splits | Completed, exit 0. |
| 22307 | Sequence-length preflight | Completed, exit 0; no silent truncation. |
| 22314 | Verify/download pinned Laya weights | Completed, exit 0; base model SHA verified. |
| 22345 | Corrected real-model privacy inference/training smoke | Completed, exit 0; an actual fine-tuned weight update was verified. |
| 22361 | FP16 batched probability equivalence probe | Failed the predeclared 0.005 probability tolerance; FP16 batching was rejected. |
| 22364 | FP32 batch equivalence probe | Completed, exit 0; 160 decisions, 100% choice agreement, max probability delta 0.0001, batch 16. |
| 22365 | Full base redaction on 36 exact and 100 injected notes | Completed, exit 0; all 136 cases succeeded. |
| 22331 | Four-epoch training, tuned redaction, downstream QA, paired comparisons | Completed, exit 0; 6 h 53 min. |
| 24196 | Final regression suite (`pytest -m 'not integration'`) | Completed, exit 0; 52 passed, 3 integration tests deselected. |

Job registry: `laya_slurm_jobs.json`. Complete output manifests and comparisons: `laya_privacy_*_full.json`, `laya_privacy_exact_comparison.md`, and `laya_privacy_injected_comparison.md`. The interrupted unbatched report remains explicitly named `*_incomplete.json`; it is not included in the headline metrics.

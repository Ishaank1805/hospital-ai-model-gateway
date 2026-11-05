# Pre-registration: retraining the selector on patients from across the dataset

Written 2026-11-05, before the wide sets are built or any training starts. The wide sets are pinned by
`data/wide_sets.lock.json` and each trained selector by `data/selector_checkpoint_<variant>.lock.json`;
both are committed before anything that depends on them runs. Evaluation rules are unchanged: the
constants at the top of `scripts/selqa_report.py` and `scripts/calib_common.py`.

## Question

On fresh patients beyond the training range, the original selector loses 3.0 SQuAD F1 points against
the full note (interval −4.8 to −1.1; `docs/prereg_fresh_sets.md`, Study A), while it lost nothing on
patients from its own training slice. Does training it on patients from across the dataset remove that
loss?

## Two selectors, one difference

Both are trained with `ishaan@fb933ed experiments/train_selector.py`, copied byte for byte to
`ported/ishaan_fb933ed/train/`, with the original job's settings: PubMedBERT
(`microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract`), 5 epochs, batch size 16, learning rate 3e-5,
positive-class weight 2.5, best epoch by validation token F1. Seed 20261105 for both.

| Selector | Training and validation patients |
|---|---|
| `narrow` (control) | The original 3,000 and 300 (IDs up to 21,096) |
| `wide` | 3,000 and 300 drawn at random from every eligible patient in the dataset, with the original training set's task mix and the original filters, excluding the original training, validation and test patients and both fresh sets |

Retraining the narrow set again separates the effect of the data from the effect of retraining, which
is not bit-reproducible on GPUs even with a fixed seed.

## Evaluations

Every evaluation uses `scripts/selqa_run.py` with five conditions (full note, section rule, selector,
random-matched, lead-matched; no Laya) and the rules of `docs/prereg_selector_qa_300.md`.

| | Selector | Test set | Role |
|---|---|---|---|
| E1 | wide | fresh | **Primary:** H1 (non-inferiority, margin 0.02) and H2 |
| E2 | narrow | fresh | Control: should resemble the original selector's Study A result |
| E3 | wide | original | Does widening cost anything on the original slice? H1 and H2 |
| W | wide − narrow | fresh | **Primary comparison:** `scripts/retrain_compare.py E1 E2`, superiority of the wide selector's SQuAD F1, paired by patient |
| E4 | wide | fresh calibration and test | Direction 3 certificate, rules of `docs/prereg_calibrated_minimization.md` |

## Stated prediction, not part of any rule

W is positive. E1's H1 difference moves from −0.030 towards zero, but its verdict stays inconclusive
at 300 patients. E2 resembles Study A. E3's H1 holds.

## What each outcome means

| Result | Reading | Next step |
|---|---|---|
| W better, E1 H1 holds | Where the training patients come from was the problem, and spreading them fixes it | Use the wide selector; certify it (E4) |
| W better, E1 H1 not shown | Spreading the data helps but does not close the gap | Larger training set, or address temporal questions directly |
| W not shown | The gap is not about where the training patients come from | Look elsewhere: label quality, the 8-sentence cap, the threshold |
| E2 clearly better than Study A | Retraining alone changed things; read W, not E1 against Study A | |
| E3 H1 fails | The wide selector trades the original slice for the rest | Report the trade-off |
| E4 certifies a threshold above 0.0 | The wide selector supports a guaranteed cut on fresh patients | Report its disclosure and test check |

## Checks built into the code

- Training refuses uncommitted code, unpinned data, an existing checkpoint directory or lock file, and
  an output directory inside the repository.
- Evaluation of a retrained selector accepts only weights whose hashes match its committed lock file.
- `retrain_compare.py` withholds its verdict unless both runs are complete and valid, on the same pinned
  test set, with the same reader, and reports how often their full-note answers agree.

## Not tested

Training-set size, other hyperparameters, and other selection rules (the threshold and the 8-sentence
cap stay as they are).

## Deviations

None yet. Record here, with date and reason, any change made after this file was committed.

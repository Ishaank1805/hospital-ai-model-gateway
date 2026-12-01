# Pre-registration: fresh calibration and test sets beyond the training range

Written 2026-11-05, before the sets are built or any run starts. The sets are pinned by
`data/fresh_sets.lock.json`, which is committed before any job is submitted. The decision rules are
unchanged from the two earlier pre-registrations: the constants at the top of
`scripts/selqa_report.py` and `scripts/calib_common.py`.

## Why

Direction 3's first full run (`reports/calib/20261105T052445Z-eca6496-full`) certified no cut. On its
calibration patients the selector lost 3.5 F1 points at threshold 0.5, against 0.5 points on the
original test set. The diagnosis:

- The selector's training, validation and test patients all have IDs up to 21,096, the first eighth of
  Asclepius, because the original script took the first usable records in dataset order. The
  calibration patients spanned the whole dataset.
- The loss grew outside that range: 0.015 for calibration patients with IDs up to 21,096 (n = 39),
  0.021 for 21,097 to 60,000, 0.053 for 60,001 to 110,000, 0.032 above 110,000.
- The missing 80% answer-alignment filter did not explain it: calibration patients who pass that filter
  lost more (0.042 at 0.5) than those who fail it (0.030).
- Text overlap with the training notes was the same for test and calibration patients (about 4% of
  8-word sequences), so this is not leakage.

The original test set therefore measures the selector only inside the slice it was trained on.

## The sets

Built once by

```
python scripts/calib_build_set.py asclepius --splits calibration=500,test=300 \
    --outside-training-range --prefix data/fresh_ --lock
```

with seed 20261105. The pool is every Asclepius record whose patient ID is above 21,096, whose patient
appears in no data file at `ishaan@fb933ed`, and that passes the original filters: the three tasks,
notes of 100 to 4,000 characters, and at least 80% of the answer's words found in note sentences, using
the original `extract_gold_spans` imported from `ported/`. One question per patient. Both sets are drawn
together with the original test set's task mix and split at random by patient, so calibration and test
patients are exchangeable by construction.

## Study A: H1 and H2 on the fresh test set

`scripts/selqa_run.py --test-set fresh`, with five conditions: full note, section rule, selector,
random-matched, lead-matched. The Laya conditions are left out because Laya's selections exist only for
the original patients. Reader, prompt, metric, bootstrap, margin and verdict rules are those of
`docs/prereg_selector_qa_300.md`: H1 is non-inferiority with margin 0.02, H2 is superiority over
random-matched. The by-ID-band table is descriptive.

**Stated prediction, not part of the rule:** from the calibration diagnostic we expect H1 to fail or be
inconclusive, with a difference around −0.03 to −0.05, and H2 to hold.

## Study B: Direction 3 on the fresh sets

`scripts/calib_run.py score --test-set fresh`, then the sweep and certify, with the grid, risks,
targets, delta and procedure of `docs/prereg_calibrated_minimization.md`. Because the two sets are
drawn together, the certificate covers the fresh test patients. Its comparison section should find no
differences; if it does, that is reported.

## Study C: re-certify the first run

`scripts/calib_run.py certify --run-dir reports/calib/20261105T052445Z-eca6496-full` with the updated
certify step. It writes a second certificate beside the first (nothing is overwritten) that reports how
the calibration and test patients differ, and labels the guarantee as covering the calibration
population only. No answers are regenerated.

## What each outcome means

| Result | Reading | Next step |
|---|---|---|
| Study A: H1 holds | The no-loss result extends beyond the training slice | The first calibration loss came from that set's mismatch; use the Study B certificate |
| Study A: H1 fails or is inconclusive | The no-loss result is confined to the training slice | Retrain the selector on patients from across the dataset and repeat Studies A and B |
| Study A: H2 holds | The selector still picks better sentences than chance outside its slice | Its ranking generalizes even if its cut is too aggressive |
| Study B: a threshold above 0.0 is certified | Calibrating per population recovers a usable cut | Report its disclosure and test check |
| Study B: only 0.0 is certified | No cut is safe at these targets beyond the training slice | Same as H1 failing: retrain, then recalibrate |

## Not tested

Retraining the selector (the follow-up), and why the dataset changes along its order.

## Deviations

None yet. Record here, with date and reason, any change made after this file was committed.

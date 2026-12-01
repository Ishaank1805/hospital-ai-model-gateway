# Pre-registration: calibrated minimization (Direction 3)

Written 2026-11-05, before any run. The settings below are the constants at the top of
`scripts/calib_common.py`; this file and that script are committed before the full job is submitted,
and every run records the commit it ran from.

## Question

Can the selector's threshold be set so that, with 95% confidence, answer quality on new patients stays
within stated bounds, while sending as little of each note as possible? And does that hold on the 300
pinned test patients?

The 300-patient run (`docs/prereg_selector_qa_300.md`) asks whether one fixed threshold, 0.5, keeps
quality. This run instead chooses the threshold from data, with a guarantee attached.

## The rule being calibrated

For a threshold tau, send every sentence whose selector score is at least tau, in note order, joined by
newlines; if none qualifies, send the best-scoring sentence alone. The grid is tau = 0.0, 0.1, ..., 0.9.
There is no 8-sentence cap, unlike the original operating point, so tau = 0.0 sends essentially the whole
note. Scores come from the PubMedBERT selector at `ishaan@fb933ed`, checkpoint `task_selector`, checked
against its committed `eval_metrics.json`.

## Data

- **Calibration:** 500 patients built by `scripts/calib_build_set.py`, none of whom appear in any data
  file at `ishaan@fb933ed` (training, validation, test, hybrid, curated, pilots). They match the test set
  on what can be checked: the same three tasks in the same proportions, one question per patient, and
  notes within the test set's length range. The builder's manifest reports the task mix and a
  two-sample KS test on note length against the test set.
- **Test:** the 300 pinned test patients (SHA-256 `96840ce0…0f63a4`), used only for the check below.

## Reader

Identical to the 300-patient run: `Qwen/Qwen2.5-3B-Instruct` at revision `aa8e7253…`, float16, greedy,
at most 100 new tokens, the original prompts. Identical contexts for the same question are answered once.

## Risks and targets

| Risk | Per-patient loss | Target | p-value |
|---|---|---|---|
| `quality_mean` | SQuAD F1 with the full note minus SQuAD F1 at tau (signed; mapped to [0, 1]) | 0.02 | betting (aGRAPA) |
| `degradation_rate` | 1 if that drop exceeds 0.25, else 0 | 0.10 | Hoeffding-Bentkus |
| `safety_omission` | share of the note's safety sentences not sent (lexicon proxy) | 0.05 | betting (aGRAPA) |

The **primary certificate** covers `quality_mean` and `degradation_rate`. The **secondary
certificate** adds `safety_omission`. The safety lexicon is a stand-in for Direction 1's tagger and is
stricter: it counts every safety sentence in the note, relevant to the question or not.

## Procedure

Learn-then-Test at delta = 0.05. For each threshold, each risk gets a p-value for "this risk exceeds its
target" from the calibration patients, read in a fixed order shuffled with seed 20261105. The
threshold's p-value is the largest over its risks. Thresholds are tested in fixed sequence from 0.0
upwards, each at level delta, stopping at the first that is not rejected. Every threshold rejected before
that point is certified. All certified thresholds control every risk at once with probability at least
0.95 over the draw of the calibration set.

The chosen threshold is the certified one that sends least on the calibration patients (ties go to the
higher threshold). If none is certified, the rule falls back to the full note.

## Check on the test patients

At the chosen threshold, and at every certified one, the report gives each risk's observed value on the
300 test patients with a 95% bootstrap interval, and whether the observed value is within target. This is
descriptive: one test set can exceed a target by chance even when the guarantee holds, because the
guarantee is about expected risk at the stated confidence.

No certificate is valid for a dry run, a smoke test, an incomplete sweep, a run on other test data, a run
from uncommitted code, or a calibration set that overlaps the selector's data.

## What each outcome means

| Outcome | Reading |
|---|---|
| A threshold above 0.0 is certified and sends clearly less than the full note; test risks within target | The guarantee is achievable at useful disclosure; carry the method to the hospital's own notes |
| Only 0.0 is certified | 500 calibration patients cannot certify any real cut at these targets; report the size needed, from the p-values |
| A certified threshold's test risk is clearly above target | Either chance, or calibration and test patients are not drawn alike; read it with the KS report |
| The secondary certificate is much more conservative than the primary | The safety proxy, not quality, limits disclosure; Direction 1's question-aware tagger is the fix |

## Checks built into the code

- `tests/test_calib.py` checks the p-values against closed forms and checks by simulation that the
  procedure's family-wise error stays under delta, including with risks exactly at target.
- The run stops if the calibration and test sets share a patient, if a calibration patient appears in
  the selector's data, if the test set is not the pinned one, or if the selector checkpoint differs from
  the committed one.
- Results are never overwritten: a second certificate is written beside the first.

## Not tested

The inference-aware risk (Direction 2) and the question-aware safety tagger (Direction 1) are not yet
built. Calibration on Indian notes, and how far the guarantee breaks when calibrated on one kind of note
and applied to another, are the follow-ups.

## Deviations

Record here, with date and reason, any change made after this file was committed.

**2026-11-05, after the first full run.** That run
(`reports/calib/20261105T052445Z-eca6496-full`) used `data/calibration_asclepius.jsonl`, built before
the builder could read the original preparation script. It matched the test set's tasks, task mix and
note-length range, but not the original 80% answer-alignment filter (232 of its 500 patients pass it)
or the dataset slice: every test patient has an ID up to 21,096, while the calibration patients span
the dataset. Its certificate is valid for patients drawn like that calibration set, not for the test
set. Three changes follow, none to the risks, targets, grid, delta or procedure:

- `certify` now compares calibration and test patients (task mix, note length, patient-ID range,
  alignment-filter pass rate), breaks the F1 loss down by patient-ID band, and labels the certificate
  as covering the calibration population only when they differ. The first run is re-certified with
  this report; its original certificate stays.
- `calib_build_set.py` now applies the original filters by default, using the copied
  `extract_gold_spans`, and can draw calibration and test sets together from one pool.
- A follow-up on jointly drawn sets beyond the training range is pre-registered in
  `docs/prereg_fresh_sets.md`.

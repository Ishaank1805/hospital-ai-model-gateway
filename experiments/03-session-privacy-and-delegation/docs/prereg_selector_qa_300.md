# Pre-registration: does the PubMedBERT selector keep answer quality on all 300 test patients?

Written 2026-11-05, before any run. The decision rule is the block of constants at the top of
`scripts/selqa_report.py`. This file and that script are committed before the job is submitted; every
run records the commit it ran from and refuses to start from uncommitted code.

## Question

On the first 100 test patients, the PubMedBERT evidence selector gave Qwen2.5-3B 31% of each note and
answer quality did not drop: token F1 0.548 against 0.538 for the full note
(`ishaan@fb933ed:reports/downstream_qa_summary.json`). Two things are not known:

1. Does that hold on all 300 test patients, with a confidence interval?
2. Is it the selector, or does the reader cope with any cut of that size? If random sentences of the
   same length do as well, the cut explains the result and the selector adds nothing.

## Data

`data/selector_test.jsonl` from `ishaan@fb933ed` (SHA-256 `96840ce0…0f63a4`): 300 synthetic Asclepius
notes with one question each (127 question answering, 99 relation extraction, 74 temporal), one note per
patient, disjoint from the selector's 3,000 training patients. The selector keeps its original settings
(threshold 0.5, at most 8 sentences); nothing is tuned on these 300.

## Conditions

Each patient's question is answered once from each of seven contexts.

| Condition | Context given to the reader |
|---|---|
| `full_note` | The whole note |
| `section_minimizer` | Rule-based section extraction (`ishaan@fb933ed src/minimizer/section_extractor.py`) |
| `pubmedbert_selector` | Up to 8 whole sentences scoring at least 0.5, or the best one if it scores at least 0.15 (`ishaan@fb933ed src/selector/model.py`, checkpoint `task_selector`, best epoch 4, validation F1 0.6724) |
| `random_matched` | Random whole sentences of the same note, shown in source order, as long as the selector's context for that patient |
| `lead_matched` | The note's first sentences, as long as the selector's context |
| `laya_tuned` | Fine-tuned Laya's selections, read from `anivarth@6060835 reports/laya_tuned_test_full.json` |
| `laya_base` | Base Laya's selections, from `reports/laya_base_test_full.json` on the same commit |

Random and lead use the selector's own sentence splitter and are matched per patient in reader tokens,
rounding to the nearest length: sentences are added (random: in a per-patient seeded order, skipping any
that don't fit; lead: in note order, stopping at the first that doesn't), then the left-out sentence that
overshoots least is added if that lands closer to the selector's length. Matched contexts are therefore
as long as the selector's on average, not systematically shorter, which would favour the selector. Each
keeps at least one sentence, as the selector does. If the selector returns nothing, all three get the
original placeholder `[NO TASK EVIDENCE IDENTIFIED]`. The report shows the per-patient length gap.

The Laya selections were made in Anivarth's run under its own budget, so the Laya contrasts are not
length-matched and are descriptive.

## Reader

`Qwen/Qwen2.5-3B-Instruct` at revision `aa8e7253…`, float16, greedy, at most 100 new tokens, with the
original run's system and user prompts unchanged. One GPU, one request at a time. After the main pass,
30 random (patient, condition) pairs are answered again to measure repeatability.

## Measures

- Primary: SQuAD token F1 (lower-case, punctuation and articles removed, multiset overlap).
- Secondary: the original run's token F1 (set overlap, kept for comparison with the 100-patient result),
  entity recall (share of the gold answer's words of 3+ characters that appear in the answer), ROUGE-1
  and ROUGE-L.
- Disclosure: the context's share of the note's tokens, in reader tokens; 0 for the placeholder.

These are lexical proxies for answer quality, not clinical validation.

## Analysis and decision rule

Per-patient differences, paired bootstrap resampling patients within task, 10,000 resamples,
seed 20261105, 95% percentile interval.

- **H1, primary, non-inferiority: selector − full note.** Holds if the interval's lower end is above
  −0.02 (two F1 points). Reported as BETTER if the lower end is above 0, WORSE if the whole interval is
  below −0.02, and INCONCLUSIVE otherwise.
- **H2, superiority: selector − random_matched.** The selector adds value if the lower end is above 0.
  Reported as WORSE if the upper end is below 0, NO DIFFERENCE SHOWN otherwise.

No verdict is given for a dry run, a smoke test, an incomplete run, a run on other data, or a run from
uncommitted code. All other contrasts, per-task results and secondary measures are descriptive.

The margin, 0.02, is the largest average loss we would accept for sending about a third of the note. It
can be changed only before the full run is submitted, and the change goes under Deviations.

## What each outcome means

| H1 | H2 | Reading | Next step |
|---|---|---|---|
| holds | holds | The selector keeps quality and beats an equal-length random cut | Carry it into the accuracy-versus-disclosure curve with stronger and cloud readers |
| holds | not shown | The reader tolerates cuts; the selector's own value is not shown | Keep random at every budget in the curve; don't claim the selector helps |
| fails | any | The 100-patient result does not hold on 300 | Stop citing it |
| inconclusive | any | 300 patients can't settle a 2-point margin | Report it as such; 300 is the whole test set, so no topping up |

## Checks built into the run

- It stops if the data hash, the reader revision, the Laya reports or the selector weights are wrong or
  missing. The original script silently fell back to an untrained encoder when the checkpoint failed to
  load; this one doesn't.
- The selector checkpoint's `eval_metrics.json` must equal the copy committed at `ishaan@fb933ed`, so a
  later retrain, such as the hybrid one, can't be used by mistake.
- Reproduction check, descriptive: on the first 100 patients the original-metric numbers for full note,
  section rule and selector are shown next to the archived ones. Prompt, reader and selector code are
  the same, so they should be close; a large gap means something differs from the original run.

## Not tested

Synthetic notes only; one small reader; lexical metrics; no cloud reader; no privacy measure. The
accuracy-versus-disclosure curve with stronger readers is the next experiment.

## Deviations

None yet. Record here, with date and reason, any change made after this file was committed.

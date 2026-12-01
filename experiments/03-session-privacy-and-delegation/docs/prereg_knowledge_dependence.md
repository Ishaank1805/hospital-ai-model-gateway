# Pre-registration: knowledge dependence, first experiment (Gate 1)

Written 2026-11-18, before any answer of this experiment is generated. Settings are the constants at the top of
`scripts/kd_run.py`; the prompt and scoring are LongHealth's own (`scripts/lh_common.py`, frozen by hash). This
file and that code are committed before `init` runs. Open models only, run locally on one workstation.

## Why

The LongHealth confirmation found that cutting the record costs stronger readers more, in three model families.
Two things could undermine that before any larger study: a ceiling effect (weak readers near chance have little
to lose), and the absence of any mechanism. The proposed paper explains the effect by knowledge dependence:
stored knowledge substitutes for disclosed context, while skill at using context complements it. This experiment
is the smallest test that can stop that direction early.

## Data and readers

LongHealth task 1, the 400 items of the confirmation run `reports/longhealth_frontier/20261117T184346Z-35e8fbc-full`
(order 0), rebuilt and checked against that run's stored hashes. Its answers are read, never changed.

- **Closed-book answers** (question and options, no documents): all 12 readers of the confirmation run.
- **Evidence-only answers and option scores:** Qwen2.5-7B, Qwen2.5-14B (AWQ), Qwen2.5-32B (AWQ), Llama 3.1 8B and
  Gemma 3 12B.

## Conditions

- **Closed:** the benchmark's prompt with an empty documents block.
- **Evidence:** every sentence that overlaps a gold answer-location span, plus one neighbouring sentence on each
  side, in document order. Items whose evidence cannot be located are excluded from evidence measures and counted.
- **Scores:** for closed, evidence, the 30% BM25 cut and the whole record, the log-probability of each option
  letter as the next token after "The correct answer is", renormalized over the five letters. Forward passes only.

## Measures and tests

1. **Flip rate (ceiling-free tax).** For each reader and item it answers correctly with the whole record, the
   share of the 10, 20, 30 and 50% cuts it answers wrongly (from the confirmation run's answers). Least-squares
   slope on log2(parameters) within a family, 95% interval from 2,000 resamples of patients. Verdict **HOLDS** if
   the interval's lower end is above zero; **FAILS** if the estimate is at or below zero; otherwise
   **INCONCLUSIVE**. Qwen2.5 is primary; Llama and Gemma are secondary. The gain rate (among items wrong with the
   whole record, the share of cuts answered correctly) is reported descriptively.
2. **Power check.** The number of items the largest Qwen reader answers correctly closed-book. At least 60 are
   needed for test 3; below that, test 3 is reported as **UNDERPOWERED** and moves to a HotpotQA pilot.
3. **Moderation (primary family).** A linear probability model of the flip rate on centred log2 size, the reader's
   closed-book correctness on the item, and their product, over whole-record-correct items; 95% interval for the
   product term from 2,000 patient resamples. **NEGATIVE** if the upper end is below zero (the knowledge-dependence
   prediction); **POSITIVE** if the lower end is above zero; otherwise **NOT SHOWN**.
4. **Evidence-only loss.** Per scoring reader, whole-record accuracy minus evidence-only accuracy, with a
   patient-cluster bootstrap interval. **ABOVE ZERO** if the lower end is above zero; **BELOW ZERO** if the upper
   end is below zero; otherwise **NOT SHOWN**.
5. **Descriptive:** closed-book accuracy by reader; mean gold-letter log-probability by condition; deltas of the
   closed, evidence and 30% conditions from the whole record, with intervals; evidence coverage.

## Gate 1 (decision rule)

| Result | Decision |
| --- | --- |
| Flip rate HOLDS, and moderation NEGATIVE (with the power check passed) or evidence-only loss for Qwen2.5-32B ABOVE ZERO | **CONTINUE** to the full knowledge-dependence study |
| Flip rate HOLDS without a moderator signal, or flip rate INCONCLUSIVE | **PILOT**: a 5-patient entity-counterfactual pilot before committing; if flat, pivot to the evidence or inference directions |
| Flip rate FAILS | **ABANDON** the capability-tax framing |

An UNDERPOWERED moderation result is not a moderator signal.

## Predictions

Flip rate HOLDS for Qwen2.5; evidence-only loss ABOVE ZERO for Qwen2.5-32B and NOT SHOWN or BELOW ZERO for the 7B and
8B readers; if the power check passes, moderation NEGATIVE.

## Limitations known in advance

20 patients, so intervals are wide; closed-book correctness on five-option questions includes guessing (20%
chance); evidence annotations may be incomplete, so evidence-only loss is an upper bound on beyond-evidence
reliance; 4-bit quantization for the two largest Qwen readers; fictional patients.

## Deviations

Record here, with date and reason, any change made after this file was committed.

- 2026-11-19: None. All 12 closed-book readers, 5 evidence readers, and 5 scoring readers ran to completion across all 400 pre-registered items and conditions without dropping any reader or altering prompts, decodings, or evaluation rules. Operational batch-size reductions (BS_SHORT=2, BS_SCORE_8B=1, BS_SCORE_LARGE=1) were applied solely for GPU VRAM stability.


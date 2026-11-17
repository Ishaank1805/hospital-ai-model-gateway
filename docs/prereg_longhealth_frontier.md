# Pre-registration: does the cost of cutting the record grow with model size? (LongHealth)

Written 2026-11-17, before any answer of this study is generated. Settings are the constants at the top of
`scripts/lhf_run.py`; the prompt and scoring are LongHealth's own (`scripts/lh_common.py`, frozen by hash).
This file and that code are committed before `init` runs. Open models only, run locally on one workstation.

## Question

The project's central claim is a capability tax: the same cut of a patient's record costs a stronger model
more, so the minimum necessary disclosure depends on which model reads it. On Asclepius it was measured with
token F1 against generated reference answers. This study tests it where answers are exact: LongHealth task 1
(20 fictional patients, 400 five-option questions, 5,040 to 6,754 words per record).

## Design

- **Items:** the 400 task-1 questions with the patient's documents in the seeded order of the LongHealth
  delegation study (order 0), so the two studies' whole-record items are identical.
- **Conditions:** the whole record, and BM25 cuts (query: question and options) keeping 10, 20, 30, 50 and 70%
  of the record's words, in document order.
- **Readers (three families):** Qwen2.5 0.5B, 1.5B, 3B, 7B, 14B (AWQ) and 32B (AWQ); Llama 3.2 1B, 3.2 3B and
  3.1 8B; Gemma 3 1B, 4B and 12B. Greedy decoding, 60 new tokens, one workstation, one software stack.
- **Robustness:** Qwen2.5-7B and 32B also answer the whole record and the 30% cut with two further seeded
  document orders.

## Measures

Accuracy by the benchmark's rule (the correct option's text appears in the answer). For each reader and
question, the **loss** at a budget is whole-record correctness minus cut correctness; the **primary loss** is
its mean over the 10, 20, 30 and 50% budgets. **Necessary disclosure:** the smallest budget whose accuracy is
within 2 points of the reader's whole-record accuracy (100% if none).

## Hypotheses and decision rules

- **H1, primary (Qwen2.5, six sizes):** the primary loss grows with size. Least-squares slope of the per-question
  primary loss on log2(parameters), 95% interval from 2,000 resamples of the 20 patients. Verdict HOLDS if the
  interval's lower end is above zero, REVERSED if its upper end is below zero, otherwise NOT SHOWN.
- **H1 in Llama and Gemma (secondary):** the same test and verdicts within each family.
- **Descriptive:** the slope at each budget; Spearman correlation of necessary disclosure with size within each
  family; whole-record accuracy by size; parse rates; the robustness readers' loss at 30% across three orders.

**Predictions:** H1 HOLDS for Qwen2.5; the slope is positive in Llama and Gemma.

## Fallback rules, fixed now

- A model that cannot be accessed, or cannot be loaded by the existing engine, or runs out of memory at batch
  size 1 with expandable segments: it is dropped and the drop is recorded under Deviations before analysis. If
  any Gemma model is dropped, the whole Gemma family is dropped (a family needs its size range).
- Batch sizes may be lowered after an out-of-memory error; documents are never truncated.

## What each outcome means

| Result | Reading |
| --- | --- |
| H1 HOLDS in Qwen, positive elsewhere | The capability tax replicates with exact answers on long records, in more than one family |
| H1 NOT SHOWN, positive slope | Consistent with the tax but not significant with 20 patients; report as such |
| H1 REVERSED | On long records, cutting helps stronger models less than weaker ones lose; the claim narrows to short notes |

## Limitations known in advance

20 patients, so intervals are wide; one document order for most readers; a BM25 cut rather than a learned
selector; AWQ quantization for the two largest Qwen models; fictional patients.

## Deviations

Record here, with date and reason, any change made after this file was committed.

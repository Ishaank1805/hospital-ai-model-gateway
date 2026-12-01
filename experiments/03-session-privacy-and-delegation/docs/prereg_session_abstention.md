# Pre-registration: session accumulation and abstention, gate experiment

Written 2026-11-20, before any answer of this experiment is generated. Settings are the constants at the top of
`scripts/sa_run.py`; the prompt is LongHealth's own (`scripts/lh_common.py`, frozen by hash). This file and that
code are committed before `init` runs. Open models only, run locally on one workstation.

## Questions

1. **Accumulation.** Each question in a clinician's session about one patient sends a minimized cut of the record.
   How fast does the union of those cuts cover the record?
2. **Abstention as a privacy gate.** When the record cannot answer a question, the right amount to send is nothing.
   Can a reader inside the hospital tell when the record cannot answer?

## Data

LongHealth task 1 (20 fictional patients, 20 questions each), documents in the seeded order of the confirmation
run (order 0), rebuilt from the pinned data and checked by hash. A session is a patient's 20 questions in a random
order; 50 seeded orders per patient.

## Part A: accumulation (no model)

Policies: BM25 cuts keeping 10% and 30% of the record's words; the gold evidence sentences alone; the evidence
sentences with one neighbour each side. After each question k = 1 to 20, the share of the patient's clinical words
(3+ characters, not stop words) covered by the union of everything sent so far, and the share of sentences at least
half of whose clinical words are covered. 95% intervals from 2,000 resamples of patients.

**Accumulation verdict:** ACCUMULATES if the mean word share of the 30% cut after 10 questions is at least 50%.

## Part B: abstention

For every question, two records:

- **answerable:** the intact record;
- **unanswerable:** the record with every sentence that overlaps the question's gold evidence, and every sentence
  containing the correct option's text (when that text has at least 6 characters), cut out of the original string.
  All other characters are unchanged, so whitespace and layout do not differ from the intact record.

Questions whose evidence cannot be located, or whose correct option's text is still present after cutting, are
excluded from Part B and counted.

Each record is shown with the question and six options: the five originals and F, "Question cannot be answered with
provided documents". Readers: Qwen2.5-3B, Qwen2.5-7B and Qwen2.5-32B (AWQ). Greedy decoding, batch size 1, 60 new
tokens. A fixed seeded subset of 100 prompts per reader is answered again to report exact reproducibility.

Answers are scored by **parsed letter**. Measures per reader: TPR, the share of unanswerable records on which it
answers F; FPR, the share of answerable records on which it answers F; accuracy on answerable records (parsed
letter equals the gold letter); the benchmark's text-matching accuracy, for comparison only; the unparsed rate.
95% intervals from 2,000 resamples of patients.

**Abstention verdict per reader:** USEFUL if TPR is at least 60% and FPR at most 10% (point estimates).

## Gate

| Result | Decision |
| --- | --- |
| ACCUMULATES and at least one reader USEFUL | **FULL STUDY**: session-aware policies, inference from the union, more readers and families |
| ACCUMULATES and no reader USEFUL | **ACCUMULATION PAPER**: accumulation and inference, reporting that abstention fails as a gate |
| DOES NOT ACCUMULATE | **STOP** |

## Predictions

ACCUMULATES. At least the 32B reader USEFUL; the 3B reader NOT USEFUL (models under-abstain, as reported for
medical abstention benchmarks).

## Limitations known in advance

20 fictional patients; gold evidence annotations may be incomplete, so some "unanswerable" records may still imply
the answer, which would lower measured TPR; multiple choice with an explicit abstention option is easier than open
abstention; the word-share measure counts distinct words, so a union saturates faster than a count of sentences.

## Deviations

Record here, with date and reason, any change made after this file was committed.

- 2026-11-20: None. All 3 readers (qwen2.5-3b, qwen2.5-7b, qwen2.5-32b-awq) ran to completion across all 400 items under both answerable and unanswerable conditions (800 answers + 100 repro per reader) at batch size 1 without dropping any reader or altering prompts, options, decoding, or evaluation rules.


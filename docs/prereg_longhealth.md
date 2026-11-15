# Pre-registration: the disclosure ladder on long clinical records (LongHealth)

Written 2026-11-15, before any answer of this study is generated. Settings are the constants at the top of
`scripts/lh_common.py` (prompts frozen by hash in each run's manifest); this file and that code are committed
before `init` runs. Open models only, all run locally on one workstation.

## Why this extension

On Asclepius the local model alone was as good as the strongest expert, so no delegation policy could show a
benefit. LongHealth's records are ten times longer (5,040 to 6,754 words per patient) and small models do
much worse on them than larger ones, so an expert can genuinely help. The question is the project's: which
model should answer, and how much of the record must it see?

## Data

LongHealth (github.com/kbressem/LongHealth, Apache-2.0), commit 479922279ce8, `data/benchmark_v5.json`
(sha256 82d34d9da47a...). 20 fictional patients, 400 five-option questions with gold evidence locations.
Downloaded by `lh_run.py fetch`, checked by hash, and never committed: the authors ask that examples not be
shared publicly, so run directories store only ids and hashes.

- **T1**: the patient's own documents in a seeded order (the benchmark's task 1). 400 items.
- **T3**: ten documents from other patients, capped at 9,000 words, none of the patient's; the sixth option
  "Question cannot be answered with provided documents" is correct (the benchmark's task 3). 400 items.

The benchmark asks each question five times with shuffled documents; this study asks once, in a seeded
order, so that every policy sees the same prompt.

## Models

Local: Llama 3.2 3B. Experts: Qwen2.5-7B (bf16), Qwen2.5-14B (AWQ) and Qwen2.5-32B (AWQ); 14B is quantized
because its bf16 weights leave no room for 12,000-token documents on the 32 GB GPU. Greedy decoding.

## Policies

| Policy | What reaches the expert |
| --- | --- |
| P0 Local only | Nothing |
| P1 Expert, whole documents | Everything |
| P2 Expert, cut | The BM25 top sentences for the question and its options, up to 30% of the words |
| P3 Rewrite | Facts the local model writes as needed |
| P4 Decompose | The local model's short answers to up to three sub-questions the expert planned without the documents |
| P5 Cut, escalate | P2, unless the expert's choice differs from the local model's; then P1 |
| **Ladder** | P4 if the expert's choice equals the local model's; else P2 if it does; else P1. Everything sent on the way counts |

## Measures

Accuracy by the benchmark's rule (the correct option's text appears in the answer); words sent (share of the
documents' clinical words that reach the expert); evidence sent (share of the gold evidence's words that
reach it, T1). Intervals resample the 20 patients (2,000 resamples).

## Hypotheses and decision rules (T1)

- **H1, headroom (descriptive):** accuracy of the largest expert with the whole documents minus the local model alone.
- **H2, primary:** for each expert, the ladder matches the expert with the whole documents while sending less:
  the paired accuracy difference (ladder minus P1) has a lower bound above -0.03, and the ladder's mean
  words sent is below 0.70. Verdict MATCHES or NOT SHOWN.
- **H3:** the ladder beats decomposition alone (P4): paired accuracy difference with lower bound above 0. BETTER or NOT SHOWN.
- **H4:** the ladder beats cut-and-escalate (P5): it sends less (upper bound of the share difference below 0)
  and loses at most 2 points of accuracy (lower bound above -0.02). BETTER or NOT SHOWN.
- **Descriptive:** T3 accuracy and disclosure for every policy; the change per doubling of expert size for
  P1 to P4 and the ladder; where the ladder stops; parse rates.

**Predictions:** H1 shows a gap of at least 10 points; H2 MATCHES for the 14B and 32B experts; H3 BETTER for all experts.

## Limitations known in advance

20 patients, so intervals are wide; single document order rather than five shuffles; BM25 rather than the
project's selector for the cut (no in-domain training); token-level choice agreement as the ladder's only
check; the sub-questions may hint at the patient's condition and are not counted as disclosure.

## Deviations

Record here, with date and reason, any change made after this file was committed.

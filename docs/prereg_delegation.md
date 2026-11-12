# Pre-registration: does a stronger cloud model have to see more of the patient?

Written 2026-11-12, before any answer of this study is generated. The settings are the constants at the
top of `scripts/deleg_common.py`, including the four prompts, which are frozen by their SHA-256 hash in each
run's manifest. This file and that code are committed before `init` runs.

## Question

The menu study found that the share of a note a model needs grows with its size (27% at 0.5B to 52% at 32B
for patient facts), so cutting what is sent costs more as the cloud model improves. In that study the cloud
model read the note. Here a local agent does the reading and the cloud model only plans and combines. The
question: **can a local agent give a hospital the benefit of a stronger cloud model without disclosing more
of the record as the cloud model grows?**

## Data and models

The same pinned question sets as the menu study (`data/menu_sets.lock.json`): the first 300 calibration and
200 test patients of each of the four question types, 2,000 in all. The local model is Llama 3.2 3B, the
menu study's strongest local option. The cloud stand-ins are Qwen2.5-7B, Qwen2.5-14B and Qwen2.5-32B (AWQ,
loaded with `autoawq`), all run on one workstation with the same software. Answers of P1 and P2 come from the
menu study's clean run (`reports/menu/20261108T112528Z-e7453cc-full`), which used the same machine, prompt and
decoding; every other answer is generated here. Greedy decoding throughout.

## Policies

| Policy | What reaches the cloud model | New answers |
| --- | --- | --- |
| P0 Local only | Nothing | Local model, whole note |
| P1 Cloud, whole note (reference) | The whole note | From the menu run |
| P2 Cloud, cut note | The selector's cut at threshold 0.5 | From the menu run |
| P3 Rewrite | Facts the local model writes as needed, from the whole note | Local rewrite, cloud answer |
| P4 Decompose | The local model's short answers to up to three sub-questions the cloud model planned without the record | Cloud plan, local answers, cloud combine |
| P5 Local check | P2's cut note, or the whole note when P2's answer and P0's disagree (F1 overlap below 0.5) | None; computed from P0, P1 and P2 |

The question goes to the cloud model in every cloud policy and is not counted as disclosure.

## Measures

- **Quality:** SQuAD F1 against the dataset's reference answer; **F1 lost** is against the same cloud model
  reading the whole note (P1), with 95% patient-bootstrap intervals.
- **Disclosure:** the share of the note's clinical words (3+ characters, not stop words) that appear in what
  reaches the cloud model, and the share of its sentences at least half of whose clinical words do.

## Hypotheses and decision rules (test patients)

- **H1, replication.** For P2, F1 lost grows with cloud model size: the slope per doubling of size has a 95%
  interval above zero. A check that the menu study's capability effect holds on these items.
- **H2, primary.** For P4, disclosure does not grow with cloud model size: the slope of the word share per
  doubling of size has a 95% interval whose upper end is below +0.02. Verdict FLAT; if its lower end is
  above zero, RISES; otherwise NOT SHOWN FLAT.
- **H3.** For each cloud model, P4 sends less than P2 and loses no more quality: the paired difference in word
  share has an upper end below zero, and the paired difference in F1 lost has an upper end below +0.01.
  Verdict BETTER or NOT SHOWN.
- **Descriptive:** P3 and P5 on the same measures; whether P4 beats P0 (does the cloud help at all); the
  sub-question count and fallback rate; results by question type.

Slopes use the three cloud models with patient-cluster bootstrap intervals (1,000 resamples).

**Predictions:** H1 holds; H2 is FLAT; H3 is BETTER for at least the two larger cloud models.

## Certificates (calibration patients)

For each of P0, P2, P3, P4 and P5 against each cloud model's whole note: certified if both "average F1 lost
exceeds 0.02" (betting test) and "more than 10% of answers lose over 0.25 F1" (Hoeffding-Bentkus) are
rejected at level 0.05 / 15, so every certificate holds jointly with probability 0.95.

## What each outcome means

| Result | Reading |
| --- | --- |
| H2 FLAT and H3 BETTER | A local agent breaks the link: a hospital can use a stronger cloud model without sending more |
| H2 FLAT, H3 NOT SHOWN | Disclosure stays flat, but decomposition costs too much quality to replace the cut note |
| H2 RISES | Even when the local model reads, stronger cloud models draw out more of the record through their sub-questions |
| P4 no better than P0 | The cloud model adds nothing the local model could not do alone on these questions |

## Limitations known in advance

Synthetic clinical notes (Asclepius); token-F1 scoring; cloud models are open stand-ins run locally, not
hosted frontier models; the sub-questions themselves may hint at the patient's condition and are reported but
not counted as disclosure; three cloud sizes give a coarse slope.

## Deviations

Record here, with date and reason, any change made after this file was committed.

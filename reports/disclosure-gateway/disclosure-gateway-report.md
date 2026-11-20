# Local–cloud disclosure gateway on long clinical records (draft)

Status 2026-11-20: rounds 1-11 and the per-patient accounting are complete. Every number below comes from committed
result files on the `orx/round-*` branches (repository `hospital-ai-model-gateway`); the pre-registration with dated
amendments is `docs/prereg_draft_retrieval.md`.

## Question

A hospital runs a small model on its own hardware and can call a stronger model outside. How much of a patient's
record must leave the hospital to get the stronger model's accuracy, counted per patient over all the questions a
clinician asks?

## Setup

- **Data.** LongHealth task 1 (400 five-option questions over 20 fictional patients, records of about 5,000-6,700
  words; 20 questions per patient). Synthetic Hospital v1.3 (fully synthetic, physician-validated EHR): 400
  exact-answer questions we generate from its ground truth per round ("which condition has been diagnosed", "when was
  X first documented"), records of about 2,000 words. Round 4 uses public+heldout patients; round 6 uses 275 unused
  train-split patients.
- **Models.** Local: Qwen3.5-2B (Qwen3.5-4B in rounds 1-2). Cloud: Qwen3.5-9B. Greedy decoding, fp16, Ada RTX 2080 Ti.
  fp16 and fp32 gave identical answers wherever both fit (round 0).
- **Scoring.** The letter the model chose; 95% intervals resample patients (2,000 resamples).

## Results

| Round | Test (pre-registered) | Result |
|---|---|---|
| 1 | Cut searched with question + local draft vs question only (10% cut, LongHealth) | **+16.3 pts** [+12.3, +20.0]; still 10.3 pts below the cloud reading everything |
| 2 | Context-preserving cut (headers, neighbours, document breaks) vs plain cut | **+6.3 pts** [+4.0, +8.5]; local quotes: +1.0 (not shown) |
| 3 | Agreement cascade (cloud on 5% cut; escalate to whole record on disagreement) vs cloud whole, LongHealth | Non-inferior: **−0.25 pts** [−1.75, +1.01] |
| 4 | Same rule, Synthetic Hospital | Non-inferior: **+0.25 pts** [−0.79, +1.28] |
| 5 | Local confidence gate, threshold transferred across datasets | LongHealth non-inferior and cheaper; Synthetic Hospital not shown (threshold too permissive). Confidence ranks local errors with AUC 0.87 and 0.92 |
| 6 | Confidence 0.95 + agreement cascade on 275 fresh patients | **Confirmed**: 0.932 vs 0.937 (−0.5 pts [−1.9, +0.8]); fewer words than the cascade (−13.0 pts) and than confidence alone (−15.1 pts) |

Baselines (from committed answers): escalating a random set of questions of the same size scores 5-6 pts lower than
escalating on disagreement; confidence alone at 0.9 needs 1.5-2× the words of confidence + agreement for similar
accuracy.

## Per-patient disclosure changes the conclusion

![Accuracy against the share of each patient's record sent](figures/per_patient_frontier.svg)

All round 1-6 disclosure figures average over questions. Replaying the policies question by question per patient
(`scripts/per_patient.py`): the confidence + agreement policy with whole-record fallback sends **100% of every
LongHealth patient's record** (it averages 27% per question; panel a, hollow vs filled marker) and fully exposes
34-36% of Synthetic Hospital patients. Policies that never send a whole record stay well below full exposure, but
recover only part of the accuracy: on LongHealth the best bounded policy reaches 0.823 (local 0.777, cloud 0.850) at
41% per patient; on fresh Synthetic Hospital patients bounded cuts add almost nothing over the local model. The
question and option text, which names diagnoses, also reaches the cloud on 43-54% of questions and is not counted in
these shares.

Dates: measured on committed outputs, the context-preserving cut sends a large share of a record's dates (71% of
Synthetic Hospital dates under the plain cascade), because each document's first line carries its encounter date.

## Bounded escalation: never send a whole record (round 8)

On disagreement, the cloud reads a cut searched with the question plus the text of the two disputed answers
("contrast") instead of the whole record. On the escalated questions the contrast 20% cut beats a draft-searched cut
of the same size (Synthetic Hospital +9.1 pts [+1.0, +18.2]; LongHealth +6.9 [−1.0, +15.5], not significant). The
pre-registered 30% per-patient budget blocked most escalations and was not significant. Without a budget
(exploratory):

| Dataset | Local only | Bounded policy | Per-patient share sent | Cloud reads everything |
|---|---:|---:|---:|---:|
| LongHealth | 0.777 | 0.843 (+6.5 pts [+2.75, +10.5]) | 44%, no patient fully exposed | 0.850 |
| Synthetic Hospital, fresh | 0.812 | 0.870 (+5.75 pts [+2.3, +9.1]) | 11%, no patient fully exposed | 0.938 |

## Date shifting costs no accuracy (round 7)

Shifting every date sent to the cloud by one random offset per patient (intervals preserved; options shifted the same
way): the confidence + agreement policy moves −0.5 pts [−1.75, +1.0] on LongHealth and +0.25 [0.0, +0.8] on Synthetic
Hospital (non-inferior on both). Unshifted answers reproduce the earlier runs exactly. Whole LongHealth records with
shifted dates lose 2.0 pts [−4.0, +0.5], likely where ages or "years since" stay unshifted.

## Confirmation on untouched patients (round 10)

The bounded policy, fixed in advance (local if confidence ≥ 0.95; else the 5% cut; on disagreement the contrast 20%
cut; never the whole record), on 400 new questions from 230 Synthetic Hospital patients never used before:

| Policy | Accuracy | Share of each patient's record sent | Patients fully exposed |
|---|---:|---:|---:|
| Local 2B alone | 0.835 | 0% | 0% |
| **Bounded policy** | **0.870** (+3.5 pts [+0.5, +6.6] vs local) | **12%** | **0%** |
| Same cascade, whole-record fallback | 0.905 | 37% | 35% |
| Cloud reads everything | 0.938 | 100% | 100% |

H15 confirmed. The bounded policy closes about a third of the local–cloud gap while capping each patient's disclosure;
the exploratory estimate from round 8 (+5.75) shrank on fresh data, as expected.

## Robustness to document order (round 11)

The same fixed bounded policy on LongHealth with each patient's documents in two further seeded orders (the frontier
study's orders 1 and 2; same questions):

| Order | Local | Bounded policy | Cloud reads everything | Policy − local | Policy − cloud | Share of each patient's record sent |
|---|---:|---:|---:|---|---|---:|
| 1 | 0.782 | 0.850 | 0.850 | +6.75 pts [+3.5, +10.25] | 0.0 [−3.25, +3.25] | 58%, none fully exposed |
| 2 | 0.790 | 0.860 | 0.858 | +7.0 pts [+4.25, +9.75] | +0.25 [−2.5, +3.25] | 57%, none fully exposed |

H16 confirmed in both orders. On LongHealth the bounded policy matches the cloud reading everything without sending any
patient's whole record; because each LongHealth patient gets 20 questions, the bounded cuts still add up to over half
of each record.

## Where the ideas come from

The LongHealth setup, prompt, BM25 cut, evidence-recall measure and document orders are Ishaan's (ported unchanged),
and the agree-or-escalate mechanism is a variant of his policy P5 ("cut, escalate on disagreement"). Searching with the
two disputed answers follows Anivarth's proposed contrast design (and his +4-pt contrast-retrieval pilot). New here:
searching with the local model's own candidate answers instead of the gold options, the context-preserving cut, the
local-confidence gate confirmed on fresh patients, per-patient disclosure accounting, bounded escalation that never
sends a whole record, per-patient date shifting, and the Synthetic Hospital exact-answer question sets. Related work:
disagreement-guided weak-to-strong routing (arXiv 2610.22245), signed rescue routing (2609.07786), PAPILLON
(2410.17127), contextual-integrity query rewriting (2606.04067), and option-contrast evidence (2611.13233).

## Limitations

Synthetic records and generated questions; one model pair with a small cloud model; multiple-choice questions whose
options themselves disclose information; word share is a proxy, not a privacy guarantee; LongHealth was reused across
rounds 1-5 (rounds 6 and 10 use untouched patients).

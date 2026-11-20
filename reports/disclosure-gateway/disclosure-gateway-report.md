# Per-question disclosure hides per-patient exposure in local–cloud clinical gateways (draft v2)

Revised 2026-11-20 after a blind review (`REVIEW.md` findings F1-F2, M1-M7). Every number below comes from committed
result files (branch `vikesh/exp/lh-disclosure-review`; analyses in `scripts/review_analyses.py` →
`data/review-analyses.json`). The pre-registration with dated amendments is `docs/prereg_draft_retrieval.md`.

## Summary

A hospital gateway runs a small model locally and calls a stronger model outside for hard questions, sending only
part of the record. Such systems are usually evaluated by how much text is sent **per question**. Counted **per
patient over all of the questions a clinician asks**, the picture changes: on LongHealth (20 questions per patient), a
confidence + agreement cascade that sends 26% of the text per question sends **100% of every patient's record**
within about 12 questions; a bounded variant that never sends a whole record still passes 50% of each record by the
17th question; and both send the patient's surname to the cloud for every patient, because every document carries it.
Accuracy gains are real and replicated (the bounded policy beats the local model by +3.5 to +7 points across five
evaluations, Holm-adjusted p ≤ 0.043), but the privacy benefit claimed by per-question metrics largely disappears
under per-patient, identifier-level accounting. All experiments are multiple-choice on synthetic records with a
9B model standing in for the cloud.

A repaired design passes a pre-registered confirmation (round 13): redact known identifiers and shift dates, let the
local model answer when it is confident or agrees with the cloud on a redacted 5% excerpt, otherwise send the
de-identified whole record, and never put option text into retrieval. On 400 new questions whose wrong options all
appear in the patient's record, it beats local by +4.0 points [+2.0, +6.25] and matches the cloud reading the original
record (+0.5 [−1.25, +2.25]), answering 74% of questions without any cloud call and escalating 9.5%.

Payload cleaning does not prevent re-identification. A provider holding a registry of the 1,268 Synthetic Hospital
patients links a de-identified whole record to the right patient 69-88% of the time with a string matcher, and the
9B model picks the right patient among ten look-alikes 96% of the time from what the cascade sends, with or without
masking every diagnosis not named in the question, and 90-92% from the questions alone. Smaller fallbacks, diagnosis
masking and Presidio do not change this; withholding identifying calls removes the accuracy gain.

## Threat model and measures

Adversary: an honest-but-curious external model provider that logs every call and links calls about the same patient
(the gateway sends no pseudonym, but record text identifies the patient). Harm: the provider learns identifiers and
clinical facts about a patient. We report, per patient and cumulatively over all their questions:

- share of the patient's record sentences sent (all policies);
- whether the patient's surname, birth date (four common formats), and main diagnosis reach the provider through the
  payload, the question, or the options (LongHealth, whose records name the patient);
- share of the patient's ground-truth diagnoses whose names reach the provider (Synthetic Hospital).

Question and option text counts as disclosed whenever the cloud is called. Earlier rounds reported per-question word
share; the per-patient measures supersede them.

## Setup

- **Data.** LongHealth task 1: 400 five-option questions, 20 fictional patients (records of 5,000-6,700 words; 20
  questions each). Synthetic Hospital v1.3 (fully synthetic, physician-validated): exact-answer questions generated
  from its ground truth ("which condition has been diagnosed", "when was X first documented"); two sets of 400 from
  275 and 230 previously unused patients (about 1.5-1.7 questions per patient).
- **Models.** Local Qwen3.5-2B; cloud Qwen3.5-9B (both run on the same Ada 2080 Ti cluster; the "cloud" is a stand-in,
  see Limitations). Greedy decoding, fp16 (identical to fp32 wherever both fit; not checked for the 9B on whole
  records).
- **Policies.** Local only; cloud reads everything; *whole-record fallback*: local answer if confidence ≥ 0.95, else
  the cloud reads a 5% cut searched with the local model's candidate answers, keep the local answer if they agree,
  else the cloud reads the whole record; *bounded*: the same, but on disagreement the cloud reads a 20% cut searched
  with the question plus the two disputed options' text (never the whole record).
- **Statistics.** Patient-cluster bootstrap intervals and patient-level sign-flip permutation tests (20,000 flips);
  Holm adjustment across the bounded-policy family.

## Results

### 1. Per-patient exposure (main finding)

![Cumulative share of the record sent against questions asked](figures/k_curve.svg)

| LongHealth (mean of 3 document orders) | Accuracy | Text per question | Record per patient | Surname sent | Birth date sent¹ | Main diagnosis sent |
|---|---:|---:|---:|---:|---:|---:|
| Local only | 0.783 | 0% | 0% | 0% | 0% | 0% |
| Cloud reads everything | 0.853 | 100% | 100% | 100% | 65% | 90% |
| Whole-record fallback | 0.859 | 26% | 100% | 100% | 65% | 90% |
| Bounded | 0.849 | 6% | 58% | 100% | 65% | 75-80% |

¹ Detected in four formats; the true rate is at least this. On Synthetic Hospital the bounded and whole-record-fallback
policies both disclose about half of each patient's diagnoses (44-52% vs 45-53%), mostly through question and option
text, while sending 11-12% vs 36-37% of the record.

With the whole-record fallback, half of a LongHealth record is out after about 4 questions and nearly all by 12. The
bounded policy grows by about 3 points per question and passes 50% at question 17 (figure). Per-patient budgets trade
accuracy almost linearly on LongHealth: 0.79 at 30%, 0.81-0.84 at 50%, the full 0.84-0.86 only at about 58%.

### 2. Accuracy (replicated)

| Evaluation | Local | Bounded | Cloud reads everything | Bounded − local [95% CI] | Holm-adjusted p |
|---|---:|---:|---:|---|---:|
| Synthetic Hospital, 230 fresh patients (round 10, confirmatory H15) | 0.835 | 0.870 | 0.938 | +3.5 [+0.5, +6.6] | 0.043 |
| Synthetic Hospital, round 6 set (exploratory) | 0.812 | 0.870 | 0.938 | +5.75 [+2.3, +9.1] | 0.006 |
| LongHealth order 0 (development data) | 0.777 | 0.838 | 0.850 | +6.0 [+1.75, +10.25] | 0.031 |
| LongHealth order 1 (robustness, H16) | 0.782 | 0.850 | 0.850 | +6.75 [+3.5, +10.25] | 0.006 |
| LongHealth order 2 (robustness, H16) | 0.790 | 0.860 | 0.858 | +7.0 [+4.25, +9.75] | 0.001 |

The bounded policy's LongHealth accuracy is close to the cloud reading everything, but non-inferiority at a 3-point
margin was not pre-registered for these rounds and is not shown in order 1 (difference 0.0, interval [−3.25, +3.25]).
LongHealth rounds reuse the 400 questions on which the design was developed; they test robustness to document order
(which changes only the local model's reading, not the BM25 cut), not new questions.

**By question type (Synthetic Hospital).** All of the bounded policy's gain comes from date questions (local 0.667-0.700
→ bounded 0.833-0.853). On "which condition" questions the bounded policy is *worse* than local (0.880-0.892 vs
0.900-0.916), and a no-model baseline that picks the only option appearing verbatim in the record, else the local
answer, scores 0.904-0.928: our question generator draws distractors that never appear in the record, so these items
can be solved by string matching.

### 3. Supporting results (rounds 1-7)

| Round | Test | Result |
|---|---|---|
| 1 | Cut searched with local candidate answers vs question only (10%, LongHealth) | +16.3 pts [+12.3, +20.0] |
| 2 | Context-preserving cut vs plain cut | +6.3 pts [+4.0, +8.5]; local quoting: +1.0 (not shown) |
| 3-4 | Agreement cascade (whole-record fallback) vs cloud reads everything | Non-inferior on both datasets (−0.25, +0.25 pts) |
| 5-6 | Confidence gate before the cascade, confirmed on fresh patients | 0.932 vs 0.937; confidence flags local errors (AUC 0.87-0.92) |
| 7 | Per-patient date shifting of disclosed text | No accuracy cost (−0.5, +0.25 pts); one offset per patient is a weak defence (offsets can be recovered from known events; ages stay unshifted) |
| 8 | Contrast cut vs candidate-searched cut on escalated questions | +9.1 pts on Synthetic Hospital (significant), +6.9 on LongHealth (not) |

Disagreement beats random escalation by 5-6 points. Unparsed answers: at most 1 of 400 per condition, scored wrong.

### 4. Redaction, de-identification and option-free retrieval (round 12, after the review)

On LongHealth order 0 and the round-10 Synthetic Hospital set (both used before, so exploratory), the cloud answered
redacted inputs: the patient's known name and birth date, provider names and every date (one per-patient shift)
replaced in payload, question and options.

| Test (vs) | LongHealth | Synthetic Hospital |
|---|---|---|
| De-identified whole record vs original whole record (H18) | −3.25 pts [−6.0, −0.25], not non-inferior | 0.0 [−1.2, +1.3], non-inferior |
| Bounded, contrast searched without option text vs with it (H17) | −3.75 [−6.25, −1.5] | −2.25 [−4.6, 0.0] |
| Bounded without option text vs local | +2.25 [−1.5, +6.0] | +1.25 [−1.9, +4.4] |
| Redacted bounded (option contrast) vs local (H19) | +5.25 [+1.25, +9.25] | +3.25 [−0.0, +6.4] |
| Redaction's cost on the bounded policy | −0.75 | −0.25 |

Without option text in retrieval, the bounded policy's gain over local is small and not significant: much of its
advantage came from the options (review F1). Redacting known identifiers costs under a point and removes the
surname and birth date from everything sent (0 of 20 LongHealth patients, from 20 of 20 and at least 13 of 20).

**Exploratory, designed after round 12:** the confidence + agreement cascade on redacted inputs, escalating to the
*de-identified* whole record (no option text in any retrieval query):

| Dataset | Accuracy | vs local | vs cloud reads everything (original) | Questions escalated |
|---|---:|---|---|---:|
| LongHealth order 0 | 0.845 | +6.75 [+3.25, +10.5] | −0.5 [−2.0, +1.25] | 26% |
| Synthetic Hospital round 10 | 0.915 | +8.0 [+5.2, +10.9] | −2.25 [−4.4, 0.0] | 23% |

It keeps most of the cloud's accuracy while never sending the patient's name, birth date, provider names or real
dates; it does send the clinical content of de-identified records for escalated questions. It has not been confirmed
on unused patients: only 112 unused Synthetic Hospital patients remain, with 9 date questions.

### 5. Confirmation on new questions (round 13, pre-registered)

400 new Synthetic Hospital questions, one per patient (these patients' other questions were used in earlier rounds):
"what was the chief complaint at the encounter on <date>" (cc-date) or "...where <diagnosis> was first documented"
(cc-dx). All five options are chief complaints from the same record, so none can be ruled out by its absence.
Policy frozen from section 4.

| | All 400 | cc-date | cc-dx |
|---|---:|---:|---:|
| Local 2B, closed book (no record) | 0.453 | 0.195 | 0.710 |
| Local 2B, whole record | 0.902 | 0.990 | 0.815 |
| Cloud 9B, original whole record | 0.938 | 1.000 | 0.875 |
| Cloud 9B, de-identified whole record | 0.945 | 1.000 | 0.890 |
| **Cascade, de-identified fallback** | **0.943** | 0.995 | **0.890** |
| Cascade − local | **+4.0 [+2.0, +6.25]** (H20 better) | +0.5 | +7.5 [+3.5, +11.5] |
| Cascade − cloud whole | **+0.5 [−1.25, +2.25]** (H21 non-inferior) | −0.5 | +1.5 [−1.5, +5.0] |
| Answered locally with confidence ≥ 0.95 | 74% | 98% | 50% |
| Escalated to the de-identified record | 9.5% | 0.5% | 18.5% |

De-identifying the whole record did not cost accuracy (H22, +0.75 [−0.5, +2.0]). Date-anchored questions are at
ceiling for every reader, so all of the gain comes from diagnosis-anchored ones, where medical knowledge alone already
gets the local model to 0.71; the cascade adds 18 points over that.

### 6. Re-identification from what is sent (linkage analysis, rounds 14-15, Presidio)

Threat: the provider holds a registry of all 1,268 Synthetic Hospital patients (age, sex, diagnoses, home
medications) and links what it receives to a registry entry. Two attackers: a string matcher (registry diagnosis
names found in the text, ranked over all 1,268; chance 0.08%) and the 9B model choosing among ten registry entries of
the same sex and age ± 5 (chance 10%).

| What the provider received | String attacker, top-1 | 9B attacker, top-1 of 10 |
|---|---:|---:|
| De-identified whole record, round-13 patients | 0.88 | – |
| De-identified whole record, round-10 set | 0.69 | – |
| Everything the cascade sent, round 13 (one question per patient) | 0.18 | 0.96 |
| Everything the cascade sent, round-10 set (questions linked per patient) | 0.47 | 0.96 |
| ... with non-question diagnosis names masked (round 15) | 0.12 / 0.28 | 0.96 / 0.96 |
| Questions and options only | 0.07 / 0.18 | 0.92 / 0.90 |

(9B attacker over patients with at least one cloud call: 105 and 130.) Age and sex add nothing to the string
attacker; diagnosis names carry the linkage. Attempted defences:

- **Smaller fallback (round 14):** a 50% de-identified excerpt instead of the whole record costs 1.25-1.75 points
  (non-inferior on LongHealth and round 13, not on the round-10 set) and leaves linkage unchanged.
- **Linkage-aware gate (offline):** withholding any call that would let the string attacker rank the patient first
  with probability ≥ 0.5 cuts linkage to 1-2% and the accuracy gain to zero (−7.75 and −4.0 points): the calls that
  help are the identifying ones.
- **Diagnosis minimisation (round 15):** masking every registry diagnosis name not in the question costs −1.5 and
  −0.25 points and halves the string attacker, but the 9B attacker is unchanged (0.96): the question itself, which
  names one of the patient's diagnoses, singles the patient out among ten look-alikes.
- **Presidio instead of our redactor:** leaves the surname in the record for 25% of LongHealth patients (ours 0%,
  using the gateway's own metadata) and destroys 3-5% of diagnosis and medication mentions; not adopted.

Payload cleaning does not stop re-identification by a provider with a registry; what protects a patient is not being
sent at all (74% of round-13 questions are answered locally). The registry is small (1,268) and the ten candidates
are look-alikes by age and sex only, so these rates are specific to this setting.

## Where the ideas come from, and related work

The LongHealth setup, prompt, BM25 cut, evidence-recall measure and document orders come from Ishaan's earlier studies
(ported unchanged); the agree-or-escalate mechanism is a variant of his policy "cut, escalate on disagreement".
Searching with the two disputed answers follows Anivarth's proposed contrast design. Model cascades with agreement or
consistency checks are established (FrugalGPT, arXiv 2305.05176; AutoMix, 2310.12963; answer-consistency cascades,
2310.03094), as are confidence and learned routing (2404.10136; RouteLLM, 2406.18665), disagreement-guided
weak-to-strong routing (2610.22245), and harm-aware cascades (2609.07786). Searching with model-written answers
follows HyDE (2212.10496) and Query2doc (2303.07678). Privacy-conscious delegation rewrites or redacts queries
(PAPILLON, 2410.17127; HaS, 2309.03057; contextual-integrity rewriting, 2606.04067). The contribution here is the
per-patient, identifier-level evaluation of such gateways and the evidence that cut-based disclosure does not prevent
patient identification; the cascade components are not new.

## Limitations

- **Options in retrieval (review F1).** The contrast query uses the text of the two disputed options; the gold option is
  in the query for 59-78% of escalated questions. Every answer is a five-way choice. No part of the pipeline has been
  shown to work with free-text questions.
- **Not a privacy defence.** Without redaction, names and diagnoses reach the provider under every policy that calls
  the cloud. Redacting known identifiers (round 12) removes the patient's name and birth date at almost no accuracy
  cost, but clinical facts and any identifiers not known to the gateway still go out; the de-identify-then-send
  baseline costs 3 points on LongHealth and nothing on Synthetic Hospital.
- **Model choice (M2).** The "cloud" 9B runs on the same cluster; a hospital with this hardware would not need a
  gateway for it. The local model was changed from a 4B to a 2B after the 4B alone matched the best 10% cut, which
  favours the gateway. No frontier model or stronger local model was tested.
- **Synthetic data and generated questions;** Synthetic Hospital "first documented" labels come from the benchmark's
  ground truth and rarely match the first verbatim mention in the text (6 of 102 checked by the reviewer).
- **Statistics.** LongHealth has only 20 patient clusters. Eleven adaptive rounds ran within about 24 hours with
  self-timestamped commits; only rounds 6 and 10 use untouched patients. Round 9 was an offline analysis folded into
  round 8 and produced no run.
- **No cost or latency measurement.** The local model reads the whole record (up to about 13.5k tokens) for every
  question and the cloud is called up to twice.

## Answers to the reviewer's questions

1. Round 9 was the per-patient budget analysis planned as a separate CPU step; it was done inside round 8's evaluation.
2. Not yet run with free-text questions (see Limitations).
3. The 9B is a stand-in; we expect a larger local–cloud gap with a frontier model, which would raise escalation rates.
4. See the threat model; sentence share is retained only as a secondary measure.
5. From the benchmark's `first_encounter_date` ground truth, not from text matching.
6. Yes: the round-8 table reported the better of the 10% and 20% variants per dataset after seeing results. The fixed
   20% policy gives 0.838 at 58% on LongHealth order 0 (now reported).
7. After: the 2B replaced the 4B once the 4B alone matched the best 10% cut.

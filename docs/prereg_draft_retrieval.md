# Pre-registration: draft-conditioned disclosure on LongHealth

Written 2026-11-19, before any answer of this study is generated. Code: `scripts/draft_retrieval.py`; settings are
the constants at its top. Motivation: `clarifications.md` items 7 and 43 and `reports/rescoring/evidence-recall-cuts.json`.

## Question

A gateway can send a cloud model a small BM25 cut of a patient's record instead of the whole record. With the
benchmark's answer options in the search query, a 10% cut keeps 0.815 of the gold evidence; with the question
alone it keeps 0.538. Real clinical questions have no options. Can a local model's own list of candidate answers
stand in for the options?

## Data

LongHealth (github.com/kbressem/LongHealth, Apache-2.0) commit 479922279ce8, `data/benchmark_v5.json`
(sha256 82d34d9d...). Task 1 only: 400 five-option questions over 20 fictional patients, each question with the
patient's own documents in Ishaan's seeded order (`lh_common.build_items`, seed 20261113, order 0). Data are never committed.

## Models

- Local: Qwen3.5-4B (revision 851bf6e8), thinking disabled.
- Cloud: Qwen3.5-9B (revision c2022362), thinking disabled.
- Hugging Face transformers 5.23.0, greedy decoding, batch size 1. Precision is decided by the fp16 check below.

## Stage 0: fp16 check (gate, run first)

The Ada GPUs (RTX 2080 Ti) have no bf16. On 130 items (100 task-1 items at the question+options 10% cut, 30 at
the whole record; fixed seeded sample), each model answers in fp16 and in fp32. fp16 is accepted for a model if
its chosen letter differs from fp32 on at most 3 of 130 items and fp16 produces no empty or non-finite output.
Otherwise that model runs in fp32 in the main study.

## Conditions (main study)

| Code | Who answers | What the cloud receives |
|---|---|---|
| L-whole | local | nothing (local model reads the whole record and options) |
| C-whole | cloud | the whole record |
| C-q@s | cloud | BM25 cut, query = question |
| C-draft@s | cloud | BM25 cut, query = question + the local model's candidate answers |
| C-opts@s | cloud | BM25 cut, query = question + the five options (reference; not deployable) |

s ∈ {5%, 10%, 20%} of the record's words; 10% is primary. The cut is Ishaan's `bm25_cut` unchanged. The local
model drafts from the whole record and the question without the options: "list up to five short candidate
answers, most likely first". Its draft is used only to build the query and is never sent to the cloud.

Answers use the benchmark's prompt (`lh_common.qa_messages`) with 100 new tokens (Ishaan used 60, which cut
off long options).

## Measures

- Primary: accuracy by the chosen letter (`lh_common.choice`). Secondary: the benchmark's text rule.
- Evidence recall of what is sent (`lh_common.evidence_recall`) and share of the record's words sent
  (`lh_common.disclosure`).
- Intervals: patient-cluster bootstrap, 2,000 resamples, seed 20261119.

## Hypotheses and decision rules (10% cut, letter accuracy)

- **H1:** C-draft@10% beats C-q@10%: paired difference with 95% lower bound above 0. BETTER or NOT SHOWN.
- **H2:** C-draft@10% is non-inferior to C-whole: paired difference with 95% lower bound above −0.03.
  NON-INFERIOR or NOT SHOWN.
- Descriptive: every condition at every share; gap closed = (C-draft − C-q) / (C-opts − C-q); L-whole as the
  local-only floor; evidence recall per condition.

## Not claimed

No real patient data. One document order. Evidence recall is word-level. A pass shows that candidate-conditioned
retrieval works on this benchmark, not that the disclosed text is safe to send.

## Amendment 1 (2026-11-19, before any study result)

The first fp16-check run ran out of GPU memory on the first whole-record prompt (about 13,000 tokens) with the
4B packed onto one 11 GB card; it had produced only fp16 answers for the 100 cut items. Changes: models are
split evenly over all four GPUs (`device_map="balanced"`); a generation that still runs out of memory is
recorded as `oom` and the run continues. The fp16 gate compares only items where both precisions finished and
requires at least 100 such items; otherwise that model runs in fp32. In the main study an `oom` answer counts as
wrong and the OOM rate is reported per condition. No thresholds, conditions or hypotheses changed.

## Amendment 2 (2026-11-19, before any study result)

The second fp16-check run still ran out of memory on all 30 whole-record prompts in fp16, and on every prompt in
fp32 because the fp16 model was never released (a bug in the cleanup helper). Changes: the cleanup now releases
the model; prompts are prefilled into the cache in 2,048-token chunks before generation, which is the same
computation (the linear-attention layers carry their convolution and recurrent state across chunks) with bounded
memory. The fp16 check logs, for the first 5 prompts, whether chunked and one-shot prefill give identical greedy
answers. No thresholds, conditions or hypotheses changed.

## Amendment 3 (2026-11-19, gate outcome; before any main-study answer)

Run c946acd9 (`reports/draft-retrieval/fp16check/`): the 4B gave byte-identical answers in fp16 and fp32 on all
130 items, including the 30 whole records (10,452 to 13,570 prompt tokens). The 9B gave identical answers on
all 78 items that fp32 could run; fp32 ran out of memory on the other 52 (all 30 whole records and 22 cut
records of 1,685 to 2,218 tokens) because 36 GB of fp32 weights leave about 2 GB per 11 GB card. No fp16 output
was empty or non-finite. Under amendment 1 the 9B would fall back to fp32, which cannot run whole records on this
hardware. Deviation: both models run in fp16. Residual risk: 9B fp16 on whole records is not compared with fp32.

## Main-study result (run b5107bd7, `reports/draft-retrieval/main/`)

H1 BETTER: C-draft@10% − C-q@10% = +0.163 [+0.123, +0.200]. H2 NOT SHOWN: C-draft@10% − C-whole = −0.103
[−0.143, −0.063]. C-draft closes 72-73% of the gap between C-q and C-opts at every share. The local model alone
(L-whole) scores 0.812; C-whole 0.850. Of the 54 items C-whole gets right and C-draft@10% gets wrong, 35 have
evidence recall below 0.9 in the cut (retrieval misses) and 15 have recall ≥ 0.9 (the C-opts@10% cut fails the
same 15 high-recall items), suggesting lost context. An exploratory agreement cascade is in
`reports/draft-retrieval/cascade-offline.json` (post hoc; not a confirmatory result).

## Round 2 (written 2026-11-19, before any round-2 answer)

Two co-equal changes to how the cut is built, each compared with C-draft at the same share, reusing the main
study's drafts, cloud model, prompt and scoring (`scripts/round2.py`):

- **C-quote@s.** The local model reads the whole record, the question and its own candidate list (not the
  options) and copies the deciding sentences (250 new tokens). Each quoted line is matched to the record sentence
  with the highest token overlap (at least 0.6 of the line's tokens). Matched sentences go first; the budget is
  filled from the draft-query BM25 ranking; flat format as C-draft.
- **C-ctx@s.** The draft-query BM25 ranking, but each chosen sentence brings its document's first sentence and
  its neighbours; output keeps documents separated and marks gaps with [...]. Same word budget rule as the cut.

Primary for each: C-x@10% − C-draft@10% (letter accuracy, patient-cluster bootstrap), BETTER if the lower 95%
bound is above 0. Descriptive: 5% and 20%, difference from C-whole, evidence recall, words sent, and for quotes the
matched share. Both are exploratory relative to the main study: the 400 items were already used.

## Round-2 results

- Context-preserving cut (run c45a76fe, `reports/draft-retrieval/round2-context/`): BETTER. C-ctx@10% −
  C-draft@10% = +0.0625 [+0.040, +0.085]; C-ctx@10% = 0.810, 0.040 below C-whole, sending 15.6% of words
  (C-draft@10% sent 13.8%).
- Local quotes first (run a15526d2, `reports/draft-retrieval/round2-quotes/`): NOT SHOWN, +0.010 [−0.0025,
  +0.025]. Matched quotes covered 0.3% of record words on average.
- Exploratory (post hoc): agree(L-whole 4B, C-ctx@5%) → C-whole scored 0.845 [0.802, 0.882] with 30% of words.

## Round 3 (written 2026-11-19, before any round-3 answer)

With the 4B local model, local-only accuracy (0.812) already matches the best 10% cut, leaving the gateway
little to add. Round 3 replaces the local model with Qwen3.5-2B (revision 15852e8c), which writes new drafts and
new whole-record answers (`scripts/round3.py`). The cloud model, prompt, decoding and items are unchanged, so the
main study's C-whole answers are reused. The cloud answers context-preserving cuts at 5% and 10%, searched with the
2B's drafts (C-ctxd) or the question alone (C-ctxq). The cascade rule was fixed from round-2 exploration before
any 2B output exists: the local answer is kept if it equals the cloud's answer on C-ctxd@5%; otherwise the cloud
answers from the whole record. Words sent = cut share + 1 for escalated items.

- **H5:** C-ctxd@10% − L-2B, lower 95% bound above 0 → BETTER.
- **H6:** cascade − C-whole, lower 95% bound above −0.03, and mean words sent ≤ 0.50 → NON-INFERIOR.
- **H7:** C-ctxd@10% − C-ctxq@10%, lower 95% bound above 0 → BETTER.
- Descriptive: cascade at 10%, disagreement rate, evidence recall, and 2B vs 4B drafts at C-ctx@10%.

H6 is the only test here whose rule was chosen on earlier data; the 2B outputs it depends on are new.

## Round-3 results (run b797bdb0, `reports/draft-retrieval/round3/`)

Local Qwen3.5-2B alone: 0.777; C-whole 0.850. H6 NON-INFERIOR: cascade agree(L-2B, C-ctxd@5%) → C-whole =
0.847, difference −0.0025 [−0.0175, +0.0101], 38.0% of words sent, 29.5% escalated. H7 BETTER: C-ctxd@10% −
C-ctxq@10% = +0.095 [+0.0625, +0.125]. H5 NOT SHOWN: C-ctxd@10% − L-2B = +0.0275 [−0.015, +0.0725].
Descriptive: cascade@10% = 0.862 with 40.7% of words.

## Round 4: confirmation on a second dataset (written 2026-11-19, before any round-4 answer)

All round 1-3 results reuse LongHealth's 400 questions. Round 4 applies the round-3 setup unchanged (Qwen3.5-2B
local, Qwen3.5-9B cloud, prompt, decoding, context-preserving cut, cascade rule with the 5% gate) to 400
exact-answer questions built from Synthetic Hospital v1.3 (github.com/sparkcpark/synthetic_hospital at
911f34c4, `benchmark_v1.3.db`, sha256 8fb8eb11...), public and heldout patients only (`scripts/sh_items.py`,
seed 20261120): 250 "which of the following conditions has been diagnosed" questions (gold: an active diagnosis;
distractors: four same-category diagnoses absent from the patient's ground truth and from the record text) and
150 "on which date was X first documented" questions (options: five of the patient's encounter dates). 226
patients; median record about 2,000 words, shorter than LongHealth. The cloud answers the whole record here.
Shares 5%, 10%, 20%. On these shorter records the context units make the 5% cut send about 12% of words; the
words-sent measure reports what is actually sent.

- **H8 (primary, confirms H6):** cascade − C-whole, lower 95% bound above −0.03, and mean words sent ≤ 0.50 →
  NON-INFERIOR.
- **H9 (confirms H7):** C-ctxd@10% − C-ctxq@10%, lower 95% bound above 0 → BETTER.
- Descriptive: H5 analogue, all conditions and shares, cascade at 10% and 20%, results by question kind.

Limits: questions are generated from templates over synthetic ground truth; distractors can be clinically odd;
evidence recall uses the whole first-encounter note as evidence, so it is coarse.

## Round-4 results (run 5ccfc5b5, `reports/draft-retrieval/round4/`)

L-2B 0.852, C-whole 0.932. H8 NON-INFERIOR: cascade 0.935 [0.909, 0.959], difference +0.0025 [−0.0079,
+0.0128], 38.0% of words, 29.5% escalated (118/400; the same counts as LongHealth round 3 by coincidence, checked
from the raw files, which share no keys). H9 NOT SHOWN: C-ctxd@10% − C-ctxq@10% = +0.010 [−0.031, +0.050];
presence 0.768 vs 0.740, date 0.840 vs 0.860 (date questions already name the diagnosis). C-ctxd@10% − L-2B =
−0.0575 [−0.097, −0.017].

## Round 5: a local-confidence gate (written 2026-11-19, before any round-5 answer)

The local Qwen3.5-2B re-answers all 800 questions (LongHealth task 1 and Synthetic Hospital round 4) with the same
prompt and greedy decoding, recording the probability of each option letter at the step that emitted its chosen
letter (softmax of raw logits; letter variants with and without a leading space summed). Confidence = the chosen
letter's probability renormalised over A-E. The answers must equal the round-3/round-4 L answers; the reproduction
rate is reported. All cloud answers already exist, so policies are scored offline (`scripts/cascade_conf.py`).

Policy π(τ): if confidence ≥ τ, the local answer is final and nothing is sent; otherwise the round-3 cascade
(cloud on C-ctxd@5%; escalate to the whole record on disagreement). τ is chosen on one dataset and evaluated on the
other: grid {0.5, 0.55, ..., 0.95, 0.99, 0.995, 0.999}; pick the τ with the lowest mean words sent whose accuracy on
the source dataset is at least C-whole − 0.01; if none qualifies, τ = 1 (no gate).

- **H10 (per target dataset, LongHealth and Synthetic Hospital):** π(τ from the other dataset) − C-whole, lower
  95% bound above −0.03, and words(π) − words(cascade), upper 95% bound below 0 (paired, patient-cluster
  bootstrap) → NON-INFERIOR AND CHEAPER.
- Descriptive: full accuracy-disclosure curve over τ, confidence AUC for local errors, and the share answered with
  nothing sent.

## Round-5 results (run fc79f96f, `reports/draft-retrieval/round5/`, `round5-confidence.json`)

The re-answers reproduced all 800 earlier local answers. Confidence ranks local errors well: AUC 0.869
(LongHealth), 0.916 (Synthetic Hospital). H10 LongHealth (τ = 0.85 chosen on Synthetic Hospital): 0.853, 26.4% of
words vs 38.0% for the plain cascade, accuracy − C-whole +0.0025 [−0.015, +0.020]: NON-INFERIOR AND CHEAPER. H10
Synthetic Hospital (τ = 0.65 chosen on LongHealth): 0.895, 11.0% of words, −0.0375 [−0.061, −0.0155]: NOT SHOWN;
the rule picked the cheapest passing threshold on the source dataset, which was too permissive for the target.
Exploratory (post hoc): τ = 0.95 gives 0.853 at 29.8% (LongHealth) and 0.932 at 24.9% (Synthetic Hospital).
Baselines: escalating a random 118 questions (the cascade's count) gives 0.799 and 0.876; confidence-only at τ = 0.9
(local if confident, else the whole record) gives 0.858 at 46.3% and 0.930 at 33.3%.

## Round 6: fresh-patient confirmation (written 2026-11-20, before any round-6 answer)

400 new questions built by `scripts/sh_items.py` (same templates and seed) from Synthetic Hospital's train-split
patients only: 275 patients, none used before (250 presence, 150 date). Same models, prompt, decoding and cuts. The
local 2B answers record letter probabilities. The policy is fixed: τ = 0.95; if the local confidence ≥ τ, the local
answer is final and nothing is sent; otherwise the cloud answers C-ctxd@5%, its answer is kept if it equals the
local answer, and otherwise the cloud answers from the whole record. Evaluation: `scripts/round6_eval.py`.

- **H11:** all three of: accuracy − C-whole lower 95% bound above −0.03; words sent − plain cascade upper 95% bound
  below 0; words sent − confidence-only at τ = 0.95 upper 95% bound below 0 → CONFIRMED.
- Descriptive: local-error AUC, every policy's accuracy and words, and the round-3 hypotheses on this set.

## Round 7: date-shifted disclosure (written 2026-11-20, before any round-7 answer)

The context-preserving cut keeps each document's first line, which in Synthetic Hospital is "Encounter date: ...";
measured on committed outputs, the plain cascade sent 39% (LongHealth) and 71% (Synthetic Hospital) of each
record's distinct dates, and the confidence 0.95 + agreement policy 30% and 34%. Round 7 tests per-patient date
shifting (`scripts/dateshift.py`): one offset per patient (365-1095 days, either direction, seeded by patient id)
applied to every date in the payload, the question and the options, so intervals and order are preserved and the
answer letter stays valid. Full dates (YYYY-MM-DD, MM/DD/YYYY, MM/DD/YY, DD.MM.YYYY, "Month D, YYYY") move by days,
"Month YYYY" by months, bare years after in/since/from/until/by/of/year/early/late/mid by years; ratios like 3/5 are
untouched. On the full records, 0.7% (LongHealth) and 0.6% (Synthetic Hospital) of distinct full dates appear
unchanged after shifting; answer option layout is unchanged on all 800 items.

On one RTX 4090 (fp16, the same pinned software), the cloud 9B answers the 5% gate cut (C-ctxd@5% with the
committed round-3/round-4 drafts) and the whole record, each with and without shifting, for LongHealth (400) and the
round-4 Synthetic Hospital set (400): 3,200 answers. Local answers and confidences are the committed round-5 ones.
Evaluation: `scripts/round7_eval.py`.

- **H12 (per dataset):** the confidence 0.95 + agreement policy with shifted cloud answers − the same policy with
  unshifted cloud answers from this GPU, lower 95% bound above −0.03 → NON-INFERIOR.
- Descriptive: the plain cascade and the whole record, shifted vs unshifted; agreement of this GPU's unshifted
  answers with the Ada answers.

### Round 7, amendment (2026-11-20, before any round-7 result)

The RTX 4090 run (2aef1a80) was cancelled before producing results; all runs stay on Ada. Round 7 runs on Ada RTX
2080 Ti (fp16, two GPUs, the same pinned environment as rounds 1-6). Nothing else changes. Round 6's outputs and
evaluation (`reports/draft-retrieval/round6/`) are committed here: H11 CONFIRMED, policy 0.932 at 28.2% of words,
−0.005 [−0.0186, +0.0079] vs C-whole.
Execution change (2026-11-20, before any round-7 result): the 3,200 cloud answers are split between two copies of the
9B, each on two GPUs of one 4-GPU Ada job (every second answer each), then merged; each answer is still one greedy
fp16 generation with the same prompt. The 2B is not loaded in this round.

## Per-patient accounting (exploratory, `scripts/per_patient.py`, `reports/draft-retrieval/per-patient-disclosure.json`)

All earlier disclosure numbers average over questions. A clinician asks many questions about one patient, so the
relevant quantity is the share of each patient's record that reaches the cloud over all of their questions. Replaying
the committed answers in question order: the confidence 0.95 + agreement policy with whole-record escalation sends
100% of every LongHealth patient's record (20 questions each) and fully exposes 34-36% of Synthetic Hospital patients
(about 1.5 questions each). Escalating to a 10% draft cut instead keeps every patient below full exposure but scores
0.823 (LongHealth; local 0.777, whole 0.850) and 0.818 (fresh Synthetic Hospital; local 0.812). Question and option
text, which also reaches the cloud, goes out on 43-54% of questions and is not counted in the shares.

## Round 8: bounded contrast escalation (written 2026-11-20, before any round-8 answer)

Escalated questions are those where the local 2B is not confident (< 0.95) and its answer differs from the cloud's on
the 5% cut (LongHealth: 101; fresh Synthetic Hospital, round 6: 99). For these only, the cloud 9B answers (Ada 2080
Ti, fp16) context-preserving cuts searched with (a) the question plus the option text of the two disputed answers
("contrast"), at 10% and 20%, and (b) the question plus the local draft, at 20% (same-size comparison). 600 answers.
Evaluation with per-patient accounting: `scripts/round8_eval.py`.

- **H13 (per dataset):** on escalated questions, C-con@20% − C-ctxd@20%, lower 95% bound above 0 → BETTER.
- **H14 (per dataset):** the bounded policy (local if confident; else the 5% cut; on disagreement the contrast 20% cut,
  never the whole record; at most 30% of any patient's record sent over all their questions, otherwise local) −
  local-only, lower 95% bound above 0 → BETTER.
- Descriptive: per-patient disclosure of every policy, contrast at 10%, escalated-question accuracy of each option.

Both datasets have been used before, so round 8 is exploratory; a policy chosen here is confirmed in round 10 on unused
Synthetic Hospital patients.

## Round-8 results (run ed7b266d, `reports/draft-retrieval/round8/`)

H13 contrast 20% − draft 20% on escalated questions: LongHealth +0.069 [−0.010, +0.155] NOT SHOWN; fresh Synthetic
Hospital +0.091 [+0.010, +0.182] BETTER. H14 (30% per-patient budget) − local: +0.015 [−0.0025, +0.0325] and +0.025
[−0.005, +0.055], both NOT SHOWN; the budget blocks most escalations. Exploratory (no budget, never the whole record):
LongHealth escalating to contrast 10% scores 0.843 at 44% of each patient's record, +0.065 [+0.0275, +0.105] over
local and −0.0075 [−0.0375, +0.020] against the cloud reading everything; Synthetic Hospital escalating to contrast
20% scores 0.870 at 11% per patient, +0.0575 [+0.023, +0.091] over local and −0.0675 [−0.096, −0.040] against the
cloud. No patient's whole record is sent.

## Rounds 10 and 11 (written 2026-11-20, before any round-10/11 answer)

Fixed bounded policy: the local 2B answers if its confidence is ≥ 0.95; otherwise the cloud 9B answers the 5% draft
cut and the local answer is kept if the two agree; otherwise the cloud answers the 20% contrast cut (question plus
the option text of the two disputed answers). The whole record is never sent. Both rounds run the full pipeline
(`scripts/pipeline.py`) and are evaluated with `scripts/bounded_eval.py`.

- **Round 10:** 400 new questions (`scripts/sh_items.py`, seed 20261121) from Synthetic Hospital train-split patients
  not used in round 6 (230 patients, none overlapping). **H15:** policy − local-only, lower 95% bound above 0 → BETTER.
- **Round 11:** LongHealth task 1 in the frontier study's document orders 1 and 2 (`build_items` seed + 1, + 2).
  **H16 (per order):** policy − local-only, lower 95% bound above 0 → BETTER. LongHealth's questions were used before,
  so round 11 tests robustness to document order, not new questions.
- Descriptive for both: accuracy against the cloud reading everything, per-patient disclosure (mean share of each
  patient's record sent; patients fully exposed) for the bounded policy and the whole-record fallback, local-error AUC.

## Round-10 and round-11 results

Round 10 (run 6042fd1d, `reports/draft-retrieval/round10/`): H15 BETTER, bounded policy 0.870 vs local 0.835, +0.035
[+0.0049, +0.0658]; 12% of each patient's record sent; no patient fully exposed. Round 11 (run 317ca2e3,
`reports/draft-retrieval/round11/`): H16 BETTER in both orders (+0.0675 [+0.035, +0.1025]; +0.070 [+0.0425, +0.0975]);
57-58% per patient. Round 7 (run 27452078, `reports/draft-retrieval/round7/`): H12 NON-INFERIOR on both datasets.

## Blind review and round 12 (written 2026-11-20, before any round-12 answer)

A blind review (`reports/disclosure-gateway/REVIEW.md`) found, among others: F1, the contrast query uses option text
(the gold option is in it for 59-78% of escalated questions); F2, identifiers reach the cloud under every policy that
calls it (confirmed in `review_analyses.py`: the patient's surname for 100% of LongHealth patients under the bounded
policy); M1, no de-identify-then-send baseline. Round 12 tests fixes on LongHealth order 0 and the round-10 Synthetic
Hospital set (both used before: exploratory). Local answers are reused; the cloud 9B (Ada 2080 Ti, fp16, two model
copies) answers:

- C-whole-red and C-gate-red for every item; C-con-red when the local answer (not confident) differs from C-gate-red.
  Redaction: the patient's known name tokens and birth date (LongHealth metadata) → [PATIENT]/[DOB]; provider names
  ("Dr. First Last") → Dr. [PROVIDER]; every date shifted by one per-patient offset; applied to payload, question and
  options.
- For items the unredacted policy escalates: a short free-text answer from the 5% cut with the question only (no
  options), then the 20% cut searched with the question + the local model's top candidate + that free-text answer
  (no option text), answered as multiple choice (C-cfree@0.2).

Hypotheses (paired, patient-cluster bootstrap; per dataset):
- **H18:** C-whole-red − C-whole, lower bound above −0.03 → NON-INFERIOR (the de-identify-then-send baseline keeps
  accuracy).
- **H17:** bounded with option-free contrast − bounded with option contrast, lower bound above −0.03 → NON-INFERIOR.
- **H19:** redacted bounded policy − local, lower bound above 0 → BETTER.
- Descriptive: leftover patient surname / birth date in everything the redacted policy sends (LongHealth), each
  policy against local and the cloud. Evaluation: `scripts/round12_eval.py`.

The multiple-choice answer format and the letter-based disagreement trigger remain; a full free-text pipeline is not
tested here.

## Round-12 results

Run 7412be07 (`reports/draft-retrieval/round12/`). H18 (de-identified whole − whole): LongHealth −0.0325 [−0.06,
−0.0025] NOT SHOWN; Synthetic Hospital 0.0 [−0.012, +0.013] NON-INFERIOR. H17 (option-free − option contrast):
−0.0375 and −0.0225, NOT SHOWN on both. H19 (redacted bounded − local): LongHealth +0.0525 BETTER; Synthetic Hospital
+0.0325 [−0.0, +0.064] NOT SHOWN. Redaction left the surname and birth date for 0 of 20 LongHealth patients.
Exploratory (designed after seeing round 12, `scripts/round12_hybrid.py`): cascade on redacted inputs with a
de-identified whole-record fallback, no option text in retrieval: LongHealth 0.845 (+0.0675 vs local, −0.005 vs
cloud whole); Synthetic Hospital 0.915 (+0.08, −0.0225).

## Round 13 (written 2026-11-20, before any round-13 answer)

Confirms the exploratory round-12 policy, frozen: the local 2B answers if its confidence ≥ 0.95 or it agrees with the
cloud 9B on the redacted 5% draft cut (question + local draft as the query); otherwise the cloud answers the
de-identified whole record (round-12 redactor: provider names, per-patient date shift; Synthetic Hospital has no
patient names or birth dates). No option text enters any retrieval query.

Items (review M3, M6): 400 new Synthetic Hospital questions (`sh_items.complaints`, seed 20261122), one per patient
(400 patients, all splits; these patients' other questions were used before, these questions were not). Every option
is a chief complaint from the same patient's record, so no option can be ruled out by its absence:
- cc-date (200): "What was the chief complaint at this patient's encounter on <date>?"
- cc-dx (200): "What was the chief complaint at the encounter where <diagnosis> was first documented?"

Per item: local draft, local whole-record answer, local closed-book answer (no record; control for answers guessable
from medical knowledge, expected for cc-dx); cloud C-whole, C-whole-red, C-gate-red. Hypotheses (paired,
patient-cluster bootstrap, all 400):
- **H20:** policy − local, lower 95% bound above 0 → BETTER.
- **H21:** policy − cloud reading the original whole record, lower bound above −0.03 → NON-INFERIOR.
- **H22:** de-identified whole − original whole, lower bound above −0.03 → NON-INFERIOR.
- Descriptive: per question type, closed-book accuracy, share confident / escalated, mean share of the record sent.
Evaluation: `scripts/round13_eval.py`.

## Round-13 results

Run bad7594b (`reports/draft-retrieval/round13/`, `round13-eval.json`). All 400: policy 0.943, local 0.902, cloud
whole 0.938, de-identified whole 0.945, local closed-book 0.453. H20 BETTER +0.040 [+0.020, +0.0625]; H21
NON-INFERIOR +0.005 [−0.0125, +0.0225]; H22 NON-INFERIOR +0.0075 [−0.005, +0.020]. 73.75% of questions answered by a
confident local model, 9.5% escalated to the de-identified whole record; mean share of the record sent 10.6%.
By type: cc-date is at ceiling (local 0.99, policy 0.995); all of the gain is on cc-dx (local 0.815, policy 0.89,
+0.075 [+0.035, +0.115]), where the closed-book local model already reaches 0.71.

## Linkage analysis and round 14 (written 2026-11-20, before any round-14 answer)

`scripts/linkage.py` (CPU, idea 1 of `reports/disclosure-gateway/related-work.md`): an attacker holding a registry of
all 1,268 Synthetic Hospital patients (age, sex, diagnosis lists) reads age, sex and registry diagnosis names from what
it received and ranks the registry by diagnosis overlap. Expected top-1 re-identification (chance 0.0008): the
de-identified whole record 0.88 (round 13) and 0.69 (round-10 set); everything the round-13 policy sent 0.18 (one
question per patient); the round-12 policy linked across a patient's questions 0.47. Escalation to the de-identified
whole record is the main source. On round-12 escalated questions the option-free 20% cut is far less accurate than the
de-identified whole record (LongHealth 0.45 vs 0.62; Synthetic Hospital 0.54 vs 0.82).

Round 14 measures the frontier between them. For every question the round-13 policy escalates in LongHealth order 0
(103), the round-10 Synthetic Hospital set (90) and round 13 (38), the cloud 9B answers redacted draft-conditioned cuts
at 25% and 50% (query = question + local draft; no option text). The policy is otherwise unchanged. LongHealth and the
round-10 set were used before (exploratory); round 13's escalated set is small (38).
- **H23 (per set):** cascade with the 50% fallback − cascade with the whole-record fallback, lower bound above −0.03 →
  NON-INFERIOR.
- Descriptive: the 25% fallback; accuracy on escalated questions; linkage top-1 / top-10 per fallback (Synthetic
  Hospital sets). Evaluation: `scripts/round14_eval.py`.

## Round-14 results

Run f1dfd72a (`reports/draft-retrieval/round14/`). Cascade with 50% fallback − whole-record fallback (H23):
LongHealth −0.0125 [−0.0325, +0.0075] NON-INFERIOR; round-10 set −0.0175 [−0.0349, −0.0025] NOT SHOWN (by 0.005);
round 13 −0.0125 [−0.025, 0.0] NON-INFERIOR. 25% fallback: −0.0325, −0.05, −0.025 (all lower bounds below −0.03 or
excluding 0). Accuracy on escalated questions (whole / 50% / 25%): 0.62 / 0.57 / 0.50; 0.83 / 0.76 / 0.61;
0.74 / 0.61 / 0.47. Registry linkage barely moves with the fallback (round-10 set top-1 0.468 / 0.464 / 0.466;
round 13 0.178 / 0.169 / 0.156): it comes from the 5% excerpts and question text, not from the escalations.

## Linkage gate, attack ablation and round 15 (written 2026-11-20, before any round-15 answer)

`scripts/linkage_gate.py` (CPU, existing answers): if the gateway withholds any cloud call that would let the string
attacker rank the patient first with probability ≥ θ, linkage falls (round-10 set top-1 0.468 → 0.022 at θ = 0.5;
round 13 0.178 → 0.014) but accuracy falls to the local model's (−7.75 and −4.0 points vs the ungated cascade): the
calls that help are the identifying ones. Attack ablation: age and sex add nothing; diagnosis names carry the linkage.
Question and options alone give top-1 0.184 (round-10 set) and 0.073 (round 13).

Round 15 (round-10 Synthetic Hospital set and round 13; both used before, exploratory for accuracy) masks, after the
round-12 redaction, every registry diagnosis name (≥ 6 characters) that does not occur in the question or options
with [CONDITION]. For every question the local model is not confident on, the cloud 9B answers the masked 5% cut and
the masked whole record; masked policy = local if confident or local == masked-cut answer, else masked whole-record
answer. Attack: per patient with any cloud call, the 9B gets everything sent under the unmasked policy, the masked
policy, or questions + options only, and ten registry profiles (age, sex, diagnoses, home medications; the patient and
nine of the same sex and age ± 5, seeded) and names one (chance 0.1).
- **H24 (per set):** masked cascade − unmasked cascade, lower 95% bound above −0.03 → NON-INFERIOR.
- **H25 (per set):** LLM attack top-1, masked − unmasked payloads, upper 95% bound below 0 → masking LOWERS linkage.
- Descriptive: masked cascade vs local and cloud, escalation rate, question-only attack, string attacker on masked
  payloads. Evaluation: `scripts/round15_eval.py`.

## Round-15 results

Run cada48c9 (`reports/draft-retrieval/round15/`, `round15-eval.json`). H24 (masked − unmasked cascade): round-10 set
−0.015 [−0.0379, +0.0074] NOT SHOWN; round 13 −0.0025 [−0.0075, 0.0] NON-INFERIOR. Masked cascade vs local +0.065 and
+0.0375. H25 (LLM attack, masked − unmasked): 0.0 on both, NOT SHOWN. The 9B attacker picks the right patient among
ten same-sex, similar-age registry entries for 96.2% of patients with any cloud call, with or without masking, and
from questions + options alone for 90.0% (round-10 set) and 92.4% (round 13). Masking lowers only the string attacker
(top-1 0.468 → 0.278 and 0.178 → 0.115). The question itself, which names one of the patient's diagnoses, is enough
to single the patient out among ten look-alikes; payload minimisation cannot remove it.

## Presidio check (run f80333d5, CPU on Ada; descriptive, no hypothesis)

`scripts/presidio_check.py`, `reports/draft-retrieval/presidio-check.json`. Whole records; Presidio 2.2.366 default
analyzer (spaCy en_core_web_lg 3.8.0), every entity replaced by its type. LongHealth (20 patients): patients with the
surname still present somewhere in the record, Presidio 25% vs ours 0%; first name 5% vs 0%; birth date 0% vs 0%;
provider surnames left 5% vs 0%. Ours uses the gateway's own patient metadata, so its zero is by construction.
Synthetic Hospital (400 round-13 patients): provider surnames left 0.03% vs 0.06%; Presidio destroys 3.1% of the
patient's diagnosis mentions and 4.7% of medication names (ours 0%) and tags 1,356 spans as US driver licences.
Presidio does not replace the known-identifier redactor; it could only add recall on identifiers the gateway does not
know (not measurable without annotations). Given round 15 (the question alone identifies the patient), no GPU round
with Presidio was run.

## Second external review and its CPU analyses (2026-11-20)

`reports/disclosure-gateway/REVIEW-2.md`: NOT READY (4/10; 6-7/10 after R1-R5). CPU parts (`scripts/review2_cpu.py`,
`reports/draft-retrieval/review2-cpu.json`):

- **R1, per-patient accounting over 50 seeded question orders.** The round-12/13 design (redacted gate, de-identified
  whole-record fallback) on LongHealth order 0 sends the whole de-identified record for 20 of 20 patients; median
  first whole-record call at question 3; share of the record sent after 1 / 3 / 5 / 10 questions 0.26 / 0.59 / 0.76 /
  0.94 (all with patient-bootstrap intervals in the file) — the same curve as the unredacted whole-record fallback.
  The round-14 50% fallback never sends a whole record but reaches 0.47 after 5, 0.69 after 10 and 0.86 after 20.
  Synthetic Hospital sets have one or two questions per patient: round-10 set 37% of patients get a whole record
  (final share 0.39); round 13 9.5% (0.11).
- **R3, attacker knowledge.** String attack top-1 (round-10 set / round 13, unmasked): full registry 0.468 / 0.178;
  primary diagnoses only 0.475 / 0.185; each registry diagnosis kept with p = 0.5: 0.296 / 0.127; diagnosis
  categories instead of names: 0.097 / 0.038. Linkage at this level needs a registry with diagnosis names. A strict
  anonymity-set count is ill-defined here: presence options name four diagnoses the patient does not have, so the
  true patient fails the subset filter for 16-50% of patients.
- **R5, label audit.** The diagnosis name almost never appears verbatim in the labelled first note (paraphrased
  there, named in later problem lists): cc-dx agrees 5, name first appears earlier 12, later 114, absent 69 (of 200);
  date items 2 / 13 / 87 / 48 (of 150). Dropping the contradicted ("earlier") items: cc-dx cascade − local +0.069
  [+0.032, +0.112] (all items +0.075); date +0.175 [+0.112, +0.246] (+0.173). Conclusions unchanged.

## Round 16 (written 2026-11-20, before any round-16 answer; second review R2 and R4)

Part A, hard-negative re-identification (R2). Patients of the round-10 Synthetic Hospital set (130) and round 13
(105) with any cloud call under the round-13 policy. Candidate sets of 10 and 50 registry entries: the patient plus
decoys of the same sex, age ± 5 and sharing every registry diagnosis of the patient named in its questions or
options; when too few exist, decoys are ranked by shared named diagnoses, then sex, then age (share of fully matched
sets reported). The 9B names one entry for five payloads: plain (what the policy sent), masked (round 15), questions +
options, questions only (no options), linkage-gated (theta 0.5; review C3). No-model baseline in the same sets: rank
by overlap of registry diagnosis names found in the text. Hypotheses (10 candidates, per set, paired patient bootstrap):
- **H26:** plain − questions + options, lower 95% bound above 0 → the payload identifies beyond the question.
- **H27:** masked − plain, upper bound below 0 → masking lowers linkage.
- Descriptive: 50 candidates; questions + options − questions only; gated − plain; the no-model baseline.

Part B, many questions per patient (R4). `sh_items.multi` (seed 20261123): 943 new questions about 100 Synthetic
Hospital patients, 8-10 each (cc-date 344, date 261, cc-dx 238, presence 100; at most two presence and four cc-date
per patient; questions identical to a round-13 question skipped; some patients' other questions were used before).
Frozen round-13 policy. Local 2B draft and whole-record answer; cloud 9B C-whole for every item, C-gate-red when not
confident, C-whole-red when local ≠ C-gate-red.
- **H28:** policy − local, lower bound above 0 → BETTER. **H29:** policy − cloud reading the original whole record,
  lower bound above −0.03 → NON-INFERIOR.
- Descriptive: per type; per-patient accounting over 50 seeded orders (share of the record sent after k questions,
  share of patients whose de-identified whole record is sent); linkage after 1, 3, 5 and 10 questions in a seeded
  order (9B hard-negative attack among 10, the no-model baseline, the string attacker over the full registry).
Evaluation: `scripts/round16_eval.py`.
- **R1 in clinical words** (run dc8ed2c8 on Ada, CPU; the teammate's measure, `deleg_common.content_words`, same 50
  orders): the round-12/13 design covers 0.27 / 0.60 / 0.78 / 0.95 of a LongHealth patient's clinical words after
  1 / 3 / 5 / 10 questions (1.0 after 20); the 50% fallback 0.17 / 0.41 / 0.56 / 0.77 (0.90 after 20). Synthetic
  Hospital round-10 set final 0.39 vs 0.25; round 13 0.12 vs 0.08.
- **Effective anonymity set** (same run; registry entries the string attacker scores at least as high as the patient;
  patients without a cloud call count as the whole registry, 1,268): round-10 set plain median 6.5, k = 1 for 44%,
  k ≤ 10 for 51%; masked 22.5, 20%, 46%; questions + options 25, 10%, 40%. Round 13 (74% of patients never call):
  k = 1 for 16% (plain), 8% (masked), 2.5% (questions + options); k ≤ 10 for 22%, 19%, 18%.
- **Router bench** (`scripts/router_bench.py`, `router-bench.json`): an oracle that escalates exactly the questions
  local gets wrong and the de-identified record gets right reaches 0.900 on LongHealth with 49 escalations and still
  sends 18 of 20 patients' whole records (first at question 6); the current cascade 0.845, 103, 20 of 20 (question 3).

## Round-16 results

Run f9c3d010 (outputs `reports/draft-retrieval/round16/`), evaluated by run 7736a97e on Ada (CPU):
`round16-eval.json`, `escalation-pattern.json`.

Part A, hard-negative re-identification (9B attacker, top-1; chance 0.10 among 10, 0.02 among 50). Decoys share the
patient's sex, age ± 5 and named diagnoses; all named diagnoses are shared in only 2-10% of sets, otherwise the most
(reported in the file).

| Payload | Round-10 set, 10 / 50 | Round 13, 10 / 50 |
|---|---|---|
| What the policy sent | 0.923 / 0.915 | 0.905 / 0.829 |
| Masked (round 15) | 0.831 / 0.800 | 0.876 / 0.800 |
| Questions + options | 0.438 / 0.415 | 0.743 / 0.562 |
| Questions only | 0.315 / 0.277 | 0.429 / 0.429 |
| Linkage-gated (47 and 49 patients) | 0.574 / 0.574 | 0.837 / 0.653 |

- **H26 (plain − questions + options, 10 candidates):** round-10 set +0.485 [+0.400, +0.569], round 13 +0.162
  [+0.086, +0.238]: HOLDS on both. The payload identifies the patient beyond the question; round 15's 0.90-0.92 from
  questions alone came from easy decoys.
- **H27 (masked − plain, 10 candidates):** round-10 set −0.092 [−0.146, −0.038] LOWERS; round 13 −0.029 [−0.067,
  0.000] NOT SHOWN. Masking helps a little; linkage stays above 0.8.
- Gated − plain: −0.32 and −0.04 (10 candidates), so the gate's linkage cut is partly real but far from the 1-2% its
  own attacker reported.

Part B, 943 new questions, 100 patients (8-10 each). Local 0.944, cloud whole 0.948, policy 0.960.
- **H28:** +0.016 [+0.005, +0.028] BETTER. **H29:** +0.012 [−0.000, +0.024] NON-INFERIOR. cc-dx +0.034, date +0.027;
  cc-date and presence at ceiling. 82.5% answered locally with confidence ≥ 0.95, 6.9% escalated.
- Per patient over 50 orders: 47% of patients get their de-identified whole record (median first at question 4);
  share of record sentences sent 0.08 / 0.21 / 0.32 after 1 / 3 / 5 questions, 0.51 after all.
- Linkage after k questions (patients with any call so far: 12 / 40 / 58 / 49 of 100 at k = 1 / 3 / 5 / 10): 9B among
  10 hard negatives 0.83 / 0.95 / 0.97 / 0.98; string attacker over the full registry 0.51 / 0.75 / 0.79 / 0.85.
- Escalation pattern: per-patient counts of calls and of whole-record escalations predict diagnosis categories no
  better than chance (2 of 17 and 1 of 17 categories beyond a two-sided 5% permutation null; max |AUC − 0.5| 0.17
  and 0.19).

## Third external review and round 17 (written 2026-11-20, before any round-17 answer)

`reports/disclosure-gateway/REVIEW-3.md`: READY AFTER MINOR EXPERIMENTS (6/10; 7/10 after M1). M1 asks what carries
the residual linkage after diagnosis masking and whether stronger minimisation stops it.

Round 17 (round-10 Synthetic Hospital set and round 13; patients with a cloud call: 130 and 105). Strong masking on
top of the round-12 redaction, for text outside the question and options: registry diagnosis names → [CONDITION];
registry home-medication names (≥ 4 characters) → [MEDICATION] (arm *medmask*); and ages → 10-year bands (arm
*strongmask*). The cloud 9B answers the strong-masked 5% cut and whole record for every non-confident question;
strong-masked policy: local if confident or agreeing with the strong-masked cut, else the strong-masked whole record.
Attack (9B, ten registry entries): decoy rule *dx* (round 16) for medmask and strongmask; decoy rule *sa* (same sex and
age ± 5 first, then shared named diagnoses) for plain, questions + options, masked, medmask and strongmask.
Hypotheses (paired patient bootstrap, per set):
- **H30:** strongmask − plain under *sa* decoys, upper 95% bound below 0 → LOWERS.
- **H31:** strong-masked cascade − unmasked cascade, lower bound above −0.03 → NON-INFERIOR.
- **H32:** plain − questions + options under *sa* decoys, lower bound above 0 → the payload identifies beyond the
  question when decoys match sex and age.
- Descriptive: medmask and strongmask under *dx* decoys; strongmask − masked, medmask − masked; the no-model baseline;
  share of *sa* sets with all decoys of the same sex and age ± 5; CPU diagnostic of the round-16 sets split by full
  match and by decoy sex and age (review 3). Evaluation: `scripts/round17_eval.py`, run on Ada (CPU stage `evalround`).

## Round-17 results

Run 20b9982d (`reports/draft-retrieval/round17/`), evaluated by run 46221ca2 on Ada (CPU), `round17-eval.json`.

| 9B attacker, ten registry entries, decoys *sa* (all same sex and age ± 5 in 99-100% of sets) | Round-10 set | Round 13 |
|---|---:|---:|
| What the policy sent | 0.962 | 0.914 |
| Diagnoses masked (round 15) | 0.900 | 0.886 |
| ... and medications masked | 0.908 | 0.886 |
| ... and ages banded (strong masking) | 0.892 | 0.886 |
| Questions + options only | 0.692 | 0.743 |

- **H30 (strong mask − plain, *sa*):** round-10 set −0.069 [−0.115, −0.031] LOWERS; round 13 −0.029 [−0.067, 0.000]
  NOT SHOWN. Masking medications and banding ages add nothing beyond diagnosis masking (strongmask − masked −0.008 and
  0.000; medmask − masked +0.008 and 0.000). The no-model baseline falls to 0.74 / 0.63 with masking; the 9B stays at
  0.89.
- **H31 (strong-masked cascade − cascade):** −0.010 [−0.029, +0.007] and −0.008 [−0.018, 0.000]: NON-INFERIOR on both;
  still better than local (+0.070, +0.033).
- **H32 (plain − questions + options, *sa*):** +0.269 [+0.192, +0.346] and +0.171 [+0.095, +0.257]: HOLDS. With
  sex- and age-matched decoys the payload still identifies the patient beyond the question, so H26 was not an age
  artefact.
- Round-16 diagnostic (dx decoys, 10): within sets whose decoys all share sex and age ± 5, plain − questions + options
  is +0.353 [+0.206, +0.500] on the round-10 set (34 patients) but +0.093 [0.000, +0.209] on round 13 (43 patients),
  which does not meet the pre-registered rule; H32 (sex- and age-matched decoys for every patient) is the test to cite.
  Fully matched sets are too few (5 and 11) to read.
What carries the residual linkage is not exact diagnosis names, medication names or ages: it survives exact-string
masking of all three and is read by the 9B but not by the string baseline, i.e. clinical content (paraphrased
diagnoses, findings, treatments) that the registry's diagnosis lists correlate with.

## Fourth external review, rounds 18 and 19 (written 2026-11-20, before any round-18/19 answer)

`reports/disclosure-gateway/REVIEW-4.md` (a new reviewer, no prior context): READY AFTER MINOR EXPERIMENTS (5/10; 7/10
after E1-E3). It also notes that the share of patients receiving a whole-record send follows from the escalation rate
alone, 1 − (1 − e)^n (0.489 predicted vs 0.47 observed in round 16), so it is a consequence, not a finding.

**Round 18 (E1, E2).** Same 235 patients and candidate sets as rounds 16-17.
- E1: the 9B with an empty payload, and with the plain payload of another patient of the same set, under the dx (round
  16) and sa (round 17) decoy rules; a no-text CPU attacker that picks the candidate most similar to the others.
  **H33 (per set and rule):** empty-payload top-1, upper 95% bound (patient bootstrap) below 0.20 → the candidate sets
  alone do not reveal the patient. Descriptive: other-patient payload, no-text CPU attacker.
- E2: the 9B sees weaker registry entries (sa decoys chosen with the full registry): each diagnosis kept with
  probability 0.5 (medications kept), or diagnosis categories only (no medications); plain and strong-masked payloads.
  **H34 (per set, plain payload):** categories-only − full registry, upper bound below 0 → linkage depends on diagnosis
  names in the registry. Descriptive: the half registry, the strong-masked payload.

**Round 19 (E3), an LLM minimiser.** For every non-confident question of the same two sets, the local 2B rewrites the
redacted 5% cut and the redacted whole record given the question and options, keeping only what the question needs;
the 9B answers the rewrites; policy: local if confident or agreeing with the rewritten-cut answer, else the
rewritten-record answer. Attack: the 9B on what that policy sent, sa decoys.
- **H35:** LLM-minimised cascade − cascade, lower bound above −0.03 → NON-INFERIOR.
- **H36:** LLM-minimised − plain payload (9B, sa decoys, round 17), upper bound below 0 → LOWERS.
- Descriptive: vs strong masking, rewrite length relative to input, the no-model baseline.
Evaluation: `scripts/round18_eval.py`, `scripts/round19_eval.py`, run on Ada (CPU stage `evalround`).

## Round-18 results

Run ab903f08 (`reports/draft-retrieval/round18/`), evaluated by run a5125159 on Ada (CPU), `round18-eval.json`.

E1, does the attacker read the text? 9B top-1 among ten (chance 0.10):

| Payload | Round-10 set, dx / sa decoys | Round 13, dx / sa decoys |
|---|---|---|
| The patient's own payload (rounds 16 / 17) | 0.923 / 0.962 | 0.905 / 0.914 |
| Another patient's payload | 0.138 / 0.100 | 0.095 / 0.076 |
| Empty payload | 0.077 / 0.054 | 0.048 / 0.076 |
| No-text CPU attacker (most typical candidate) | 0.320 / 0.279 | 0.241 / 0.239 |

- **H33:** empty-payload upper 95% bound 0.107-0.143 (Wilson; one observation per patient, so equal to the patient
  bootstrap up to resampling noise), below 0.20 in all four: HOLDS. The 9B reads the text; without it, or with another
  patient's text, it is at chance. The candidate sets do carry a structural cue (the true patient is the most typical
  member 24-32% of the time), but the 9B does not exploit it.

E2, a weaker registry (sa decoys chosen with the full registry; the 9B sees weaker entries):

| Payload, registry | Round-10 set | Round 13 |
|---|---:|---:|
| Plain, full | 0.962 | 0.914 |
| Plain, each diagnosis kept with p = 0.5 | 0.877 (−0.085 [−0.138, −0.031]) | 0.771 (−0.143 [−0.229, −0.067]) |
| Plain, diagnosis categories only, no medications | 0.608 (−0.354 [−0.438, −0.269]) | 0.514 (−0.400 [−0.505, −0.295]) |
| Strong-masked, full / half / categories | 0.892 / 0.785 / 0.531 | 0.886 / 0.714 / 0.514 |

- **H34:** categories − full, upper bounds −0.269 and −0.295: HOLDS. Linkage depends on diagnosis names in the
  registry, but with categories only the 9B still picks the right patient 0.51-0.61 of the time (5-6× chance), unlike
  the string attacker (0.10).
- Coverage formula (review 4): round-16 escalation rate 0.069; share of patients with a whole-record send 0.470
  observed vs 0.489 predicted by 1 − (1 − e)^n.

## Round-19 results

Run c103019f (`reports/draft-retrieval/round19/`), evaluated by run d9557f71 on Ada (CPU), `round19-eval.json`. The 2B
mostly answered instead of rewriting: 451 of 556 rewrites are 15 words or fewer (median 8 words; 11-18% of the cut's
words, 1.5-1.7% of the record's).

| | Round-10 set | Round 13 |
|---|---:|---:|
| Accuracy: local / cascade / strong-masked / LLM-minimised | 0.835 / 0.915 / 0.905 / 0.887 | 0.902 / 0.943 / 0.935 / 0.907 |
| H35, LLM-minimised − cascade | −0.028 [−0.057, 0.000] NOT SHOWN | −0.035 [−0.060, −0.013] NOT SHOWN |
| LLM-minimised − local | +0.053 [+0.018, +0.084] | +0.005 [−0.020, +0.030] |
| 9B top-1, sa decoys: plain / strong-masked / LLM-minimised | 0.962 / 0.892 / 0.792 | 0.914 / 0.886 / 0.743 |
| H36, LLM-minimised − plain | −0.169 [−0.238, −0.108] LOWERS | −0.171 [−0.257, −0.095] LOWERS |

Questions + options alone give 0.692 / 0.743 under the same decoys (round 17), so the minimiser brings linkage to about
the floor set by what the question itself reveals, at a cost of about 3 points; on round 13 the gain over local is
gone. Because the rewrites are mostly the 2B's answer, this is a degenerate minimiser.

## Round 20 (written 2026-11-20, before any round-20 answer): an extractive LLM minimiser

Same sets and policy as round 19, but the 2B only selects: it sees the redacted text as numbered sentences and lists
the numbers needed (at most 8 from the 5% cut, 15 from the whole record); those sentences are sent verbatim. Keys and
details in `scripts/round20.py`.
- **H37:** extractive-minimised cascade − cascade, lower bound above −0.03 → NON-INFERIOR.
- **H38:** extractive-minimised − plain payload (9B, sa decoys), upper bound below 0 → LOWERS.
- Descriptive: against round 19 and strong masking; share of empty selections; selected share of the input.
Evaluation: `scripts/round20_eval.py` (round19_eval with the extractive keys), on Ada.

## Round-20 results, and the end of the experiments

Run 4d404508 (`reports/draft-retrieval/round20/`), evaluated by run 4c5a0627 on Ada (CPU), `round20-eval.json`. The
2B followed the selection format (median 1 sentence from the cut, 3 from the record; 19 of 278 cut selections empty),
so the cloud saw 0.3-3% of the words.

| | Round-10 set | Round 13 |
|---|---:|---:|
| Accuracy: cascade / rewriter (round 19) / extractive | 0.915 / 0.887 / 0.807 | 0.943 / 0.907 / 0.880 |
| H37, extractive − cascade | −0.108 [−0.142, −0.073] NOT SHOWN | −0.063 [−0.090, −0.038] NOT SHOWN |
| Extractive − local | −0.028 [−0.061, +0.005] | −0.023 [−0.048, +0.003] |
| 9B top-1, sa decoys: plain / rewriter / extractive | 0.962 / 0.792 / 0.838 | 0.914 / 0.743 / 0.829 |
| H38, extractive − plain | −0.123 [−0.177, −0.069] LOWERS | −0.086 [−0.152, −0.029] LOWERS |

The extractive minimiser is dominated by round 19's rewriter on both axes and falls below the local model on
accuracy. Neither minimiser keeps the cascade's accuracy (H35 and H37 not shown), so neither gets a confirmation round
(stopping rule in the conversation log: confirm only a defence worth leading with). The defence frontier on these two
sets: plain payload 0.91-0.96 linkage at full accuracy; exact-string masking 0.89 at about −1 point; the 2B rewriter
0.74-0.79 (the questions-and-options floor is 0.69-0.74) at about −3 points; the extractive selector 0.83-0.84 at −6 to
−11 points.

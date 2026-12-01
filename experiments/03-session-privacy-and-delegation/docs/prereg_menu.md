# Pre-registration: which model, and how much of the record?

Written 2026-11-07, before the sets are built or any model answers. The settings are the constants at
the top of `scripts/menu_common.py`; this file and that code are committed before the sets are built,
the sets are pinned by `data/menu_sets.lock.json`, and every run records the commit it ran from.

## Question and the conclusion it builds to

For each kind of question clinicians ask about a patient, which language model should a hospital use,
and how much of the record must it send, to get answers it can certify as good enough while disclosing
as little as possible?

The conclusion the four steps build to: no single model and cut is best; a menu chosen per question
type, each entry certified, gives the same certified quality as any one-size policy while sending less.
The science underneath: capability lowers the share of the record a model needs when the answer comes
from medical knowledge, and raises it when the answer is a fact about the patient.

## Data

`scripts/menu_build_sets.py` draws from Asclepius, excluding every patient used before (the selector's
data, both fresh sets, the wide training sets). Four question types from the same notes:
`patient_fact` (Question Answering), `timeline` (Temporal Information Extraction), `relation`
(Relation Extraction), `terminology` (Abbreviation Expansion). No answer-alignment filter; each question
records its grounding score (the share of the answer's content words found in the note) and whether it
passes the original 80% filter. One question per patient; notes of 100 to 4,000 characters.

| Set | Patients per type | Patient IDs | Use |
|---|---:|---|---|
| calibration | 600 | 21,097 to 110,000 | Steps 1 and 2; Step 3 learns on a third, certifies on two thirds |
| test | 200 | 21,097 to 110,000, drawn with calibration | Step 3's comparison |
| shift | 150 | above 110,000 | Step 4 |

## Readers and answers

Nine open models: Qwen2.5-Instruct at 0.5B, 1.5B, 3B (revision `aa8e7253`), 7B, 14B and 32B-AWQ, and
Llama 3 Instruct at 1B, 3B and 8B. Each reader answers with the prompt
of the 300-patient run, greedy, at most 100 new tokens. One engine (Hugging Face or vLLM) for every open
reader in a run, fixed when the run is scored; each reader's revision is recorded on first use.

**The Step 3 reference** is `openai/gpt-oss-120b`, hosted by Groq, which receives these synthetic notes
only. It answers the whole note for every patient in all three sets and the cut 0.5 for the test set,
about 4,600 requests, and nothing else, so it is the yardstick and not a menu candidate. Settings: the
same system and user prompts, temperature 0, reasoning effort low, reasoning hidden, at most 1,024
completion tokens; the final answer is cut to its first 100 Qwen2.5-3B tokens, the open models' cap. It
takes no part in Steps 1 and 2. Answers that come back empty are counted and reported.

The minimizer is the original PubMedBERT selector. Its sentence scores give the cuts: the whole note
as written, then every sentence scoring at least 0.1, 0.2, ..., 0.9 (the best sentence alone if none
does). Share sent is in Qwen2.5-3B tokens.

## Step 1: measure (descriptive)

For each reader and question type, on the calibration set: the full-note SQuAD F1, the frontier of F1
lost against the reader's own full note at each cut, and the necessary disclosure (the smallest average
share among cuts losing at most 0.02 on average), with a 95% patient bootstrap interval.

## Step 2: explain

**Primary test.** On the Qwen2.5 family, per-question loss at cuts 0.3, 0.5 and 0.7 is fitted by least
squares on log2(model size), grounding, their product, and fixed effects for cut and question type.
The product's 95% interval comes from 1,000 bootstrap resamples of patients. **POSITIVE** (capability
costs more the more the answer is written in the note) if the interval's lower end is above 0;
**NEGATIVE** if its upper end is below 0; **NOT SHOWN** otherwise. The Llama family is the replication:
the same sign is required for the finding to be called robust.

Secondary, descriptive: the capability slope for low-grounding (< 0.5) and high-grounding (>= 0.8)
questions and per question type; and the mechanism. For Qwen2.5 at 1.5B, 7B and 14B on 150 calibration
patients (spread over the four types), each sentence is removed in turn. A sentence is needed if
removing it costs at least 0.10 F1. Reported: sentences needed per patient, and the share of needed
sentences the selector scores at least 0.5.

**Prediction:** POSITIVE in both families; the capability slope is above 0 for record types and at or
below 0 for terminology; stronger readers need more sentences.

## Step 3: decide

The reference is gpt-oss-120b with the whole note. If it has not answered every whole note and every
test cut 0.5, the reference is Qwen2.5-32B-AWQ, then Qwen2.5-14B, with the switch recorded under
Deviations before Step 3 runs.
Readers up to 8B count as local (nothing leaves the hospital; share sent 0); larger ones are treated
as hosted outside the hospital, so what they are sent counts as disclosure. For each question type:

1. Every (reader, cut) except the reference's whole note is a candidate.
2. On a third of that type's calibration patients, candidates are ordered by average F1 lost against the
   reference, safest first; those losing more than 0.02 there are dropped.
3. On the other two thirds, candidates are tested in that order, stopping at the first not certified:
   both "average F1 lost exceeds 0.02" (betting test) and "more than 10% of answers lose over 0.25 F1"
   (Hoeffding-Bentkus) must be rejected at level 0.05 / (number of question types).
4. The menu entry is the certified candidate that sends least, ties to the smaller model; if none is
   certified, the reference with the whole note.

With probability at least 0.95, every entry of the menu holds at once on patients drawn like the
calibration set. On the test set the menu is compared with: the reference with the whole note, the
reference with the fixed cut 0.5, and the best local reader with the whole note. Reported: F1, F1 lost
against the reference with 95% intervals, share sent, cloud tokens, safety sentences left out.

**Pre-registered verdicts:** (a) quality non-inferior: the upper end of the menu's F1 lost against the
reference is below 0.02; (b) the menu sends less than the reference with the whole note, and less than
the reference with the fixed cut (upper end of the paired difference in share below 0); (c) the question
types about the patient's facts served by a smaller or local model.

**Prediction:** (a) and (b) hold; (c) names at least one record type.

## Step 4: validate

The frozen `menu.json` on the shift set: F1 lost against the reference per question type with
intervals, whether each entry stays within 0.02, and a check that compares calibration and shift
patients (note length, grounding, ID range). **Prediction:** the check flags the shift, and at least one
entry exceeds its target there, which is what the check is for.

The retrained selectors (narrow and wide) and, after ethics approval, de-identified hospital notes
processed locally repeat Steps 1 to 4 as robustness runs, each pre-registered as a deviation of this
file before it runs.

## What each outcome means

| Result | Reading |
|---|---|
| Step 2 POSITIVE, Step 3 (a) to (c) hold | The full conclusion: choose model and cut per question type, from a certified menu |
| Step 2 NOT SHOWN, Step 3 (a) and (b) hold | A menu still beats one-size policies, but the choice of model does not depend on where the answer lives |
| Step 3 (b) fails | The simple policy is as good; the hospital keeps it, now with a certificate |
| Most menu entries fall back to the reference | 600 calibration patients per type cannot certify the cuts at these targets; report the size needed |

## Deviations

Record here, with date and reason, any change made after this file was committed.

- 2026-11-07, before any set was built or any model ran: the Gemini reader was removed. The ladder is the
  nine open models, and the reference is the largest of them.
- 2026-11-07, before Step 3 ran: `openai/gpt-oss-120b`, hosted by Groq, was made the Step 3 reference, with
  the scope and settings above. Steps 1 and 2 are unchanged; the open-model fallbacks stay as written.
- 2026-11-07, after the smoke test and before the full run: `qwen2.5-32b-awq` is not run, because neither
  autoawq nor vLLM is installed in the cluster environment. The Qwen2.5 ladder in Steps 1 and 2 is 0.5B to
  14B, and the reference's fallback is Qwen2.5-14B. Separately, the Groq client now sends its own
  User-Agent header, since Cloudflare rejected Python's default one (error 1010); no setting of the
  reference changed.
- 2026-11-08, after the full run (`reports/menu/20261107T180225Z-5553d15-full`) and before its formal
  Step 3 and Step 4 reports:
  - **gpt-oss-120b is dropped.** It answered 640 of its 4,600 reference contexts and will not be continued.
    Following the pre-registered fallback order, the Step 3 reference is `qwen2.5-32b-awq`.
  - **Correction:** the previous note said 32B would not run. It did run in the full run, but no session
    record shows how; its answers, and those of `qwen2.5-14b` (also without a session record), are used only
    if they pass the recheck below.
  - **Disclosure:** that run's first `menu` and `validate` reports and its `menu.json` used 32B as the
    reference automatically, before this switch was recorded. They are kept unchanged. The formal Step 3 and
    Step 4 reports are produced after this note is committed, with the reference named explicitly; the code
    now refuses to fall back on its own.
  - **Disclosure:** the operator made two code changes outside the plan. Commit `5553d15` skips empty
    selection estimates, which occur only when a question type has fewer than 3 calibration patients (the
    smoke test), not in the full run. Commit `262791c`, made after the run was scored, added a silent
    fallback between two AWQ loaders; it is replaced by an explicit `--awq-loader` option whose value is
    recorded in each reader's details.
  - **Recheck rule, fixed before any recheck runs.** For `qwen2.5-3b` (the control, whose session record is
    complete), `qwen2.5-14b` and `qwen2.5-32b-awq`, the same 200 randomly chosen contexts are answered again
    with the current code. A reader's stored answers are accepted if their exact-match rate is at most 0.10
    below the control's and the mean F1 between stored and new answers is at least 0.90. 32B is rechecked
    with the `transformers` loader (the code at the run's commit); if that fails, also with `autoawq`, and
    both results are reported. If 32B fails both, the reference becomes `qwen2.5-14b` if 14B passes, and
    Steps 3 and 4 are re-run. If 14B also fails, every result involving 14B or 32B is reported as unverified.
  - **Pending:** the Llama replication (gated models, needs an `HF_TOKEN`). Step 2's finding is called robust
    only once it runs, as written above.
- 2026-11-08, after the operator's provenance report and before any recheck ran:
  - **What the operator reported.** The stored answers of `qwen2.5-14b`, `qwen2.5-32b-awq` and the final
    `qwen2.5-7b` came from a workstation (`slc-ltrc`, RTX PRO 4500; Python 3.12.3, PyTorch 2.11.0,
    Transformers 5.22.1, virtual environment `/home/ishaan/env`); 32B loaded through AutoAWQ 0.2.9,
    installed there on 2026-11-08 at 00:00 IST, and an uncommitted `awq_loader_hook.py`. `qwen2.5-0.5b`,
    `1.5b` and `3b` came from the cluster (Transformers 4.57.1; GTX 1080 Ti and RTX 2080 Ti). 7B ran on both
    machines and the workstation's answers replaced the cluster's. The 3B answer file was deduplicated by
    hand after two jobs wrote to it at once. The command line reported for the workstation uses options the
    runner does not accept, so it is not taken as the record; the recheck is.
  - **Recheck rule, revised.** The control becomes `qwen2.5-0.5b`, the only reader with one session, one
    machine and an answer file never edited; it is rechecked on the cluster. Every other reader is rechecked
    on the machine and software its stored answers came from: 1.5B and 3B on the cluster; 7B, 14B and 32B on
    the workstation, 32B with the `transformers` loader first and `autoawq` second, never with the hook. Same
    200 contexts and the same thresholds as above. Fallback order for the reference is unchanged.
  - **Cross-stack check.** 0.5B and 3B are also re-answered on the workstation, and their agreement with
    their stored cluster answers is reported. If it meets the same rule, the two software stacks are treated
    as interchangeable. If not, Step 2 is confounded, since software lines up with model size (0.5B to 3B on
    one stack, 7B to 32B on the other), and the cluster-produced readers are re-answered in full on the
    workstation before Step 2 is reported.
  - **Provenance kept, nothing overwritten.** The workstation's session log, the hook file, the
    environment's package list and the operator's report are added as new files under `provenance/` in the
    run directory. The cluster checkout holding an older, untracked copy of the run is left untouched; work
    continues in a fresh checkout.
- 2026-11-08T11:23:21Z, after the rechecks (`reports/menu/20261107T180225Z-5553d15-full/rechecks/summary-20261108T112321Z.md`): cross-stack check on qwen2.5-0.5b (slc-ltrc) had exact match 0.625 vs control 0.730 (difference 0.105, exceeding the 0.10 tolerance). As the rule above requires, every reader is answered again on one machine, slc-ltrc (NVIDIA RTX PRO 4500 Blackwell; Python 3.12.3, PyTorch 2.11.0+cu128, Transformers 5.22.1), in a new run, scored at commit `dff32bd` from the same pinned sets. The new run replaces `20261107T180225Z-5553d15-full` for every reported result; the earlier run is kept unchanged. 32B is loaded with the `autoawq` loader, recorded in its details.
- 2026-11-09T08:00:00Z: meta-llama/Llama-3.1-8B-Instruct could not be accessed (HTTP 403 Client Error: Access to model meta-llama/Llama-3.1-8B-Instruct is restricted and you are not in the authorized list). The Llama replication family was answered using llama3.2-1b and llama3.2-3b across 4 GPUs on cluster Ada; Step 2 replication crossover test is reported with those completed models.
- 2026-11-09, corrections after the autonomous run:
  - The note dated 2026-11-08T11:23:21Z says the clean run was scored at commit `dff32bd`. It was scored at
    `e7453cc`, as its directory name and manifest record.
  - `llama3.2-1b` and `llama3.2-3b` were answered on the cluster (GTX 1080 Ti; Transformers 4.57.1), not on
    slc-ltrc as the clean re-run required. Their within-family comparison (the Step 2 replication) is on one
    machine, but comparisons between Llama and Qwen readers in Steps 1 and 3 mix machines. Their session
    records are not in the run's `sessions.jsonl` and they were not rechecked, so their answers are reported as
    unverified. With `llama3.1-8b` inaccessible, the replication family has two sizes.
  - `qwen2.5-32b-awq`'s session record is also missing from the clean run's `sessions.jsonl`. Its answers
    passed the recheck (0.955 exact match, 0.994 mean similarity), which stands in for the missing record.
  - `reports/menu/AUTONOMOUS_REPORT.md` misreports the "materially different" column of its first recheck
    table; the committed summary files are correct. See `reports/menu/ERRATA_AUTONOMOUS_REPORT.md`.
- 2026-11-09T20:22:00Z: Access to `meta-llama/Llama-3.1-8B-Instruct` was granted on Hugging Face. The model was answered in full on slc-ltrc (21,462 / 21,462 contexts; batch size 8). The complete 3-reader Llama replication family (1B, 3B, 8B) was evaluated in Step 2, yielding a coefficient of -0.0181 (95% CI -0.0313 to -0.0050, NEGATIVE).

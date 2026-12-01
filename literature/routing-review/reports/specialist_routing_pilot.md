# Can Kev route medical questions to the right specialist? (pilot, 2026-10-29)

Pre-registration: `docs/pilot_prereg.md` (SHA-256 `f6999f58…`, fixed before any answer existed). Plan: `SYSTEM.md` 6.4.

**Answer: no. Routing with Kev hurts.** Given a card describing each model, zero-shot Kev-9B picked models that
were right 54.3% of the time on 5,314 held-out questions, against 57.6% for always using the merged
MediPhi-Instruct, the best single model. Kev minus best single: **−3.3 points (95% CI −4.4 to −2.2)**. Verdict under
the pre-registered rule: **ROUTING HURTS**.

## Setup

- Pool (6): the five MediPhi experts (`microsoft/MediPhi-PubMed`, `-Clinical`, `-MedWiki`, `-Guidelines`,
  `-MedCode`; Phi-3.5-mini, 3.8B, each fine-tuned on one medical corpus and merged back at 10%) and the merged
  `microsoft/MediPhi-Instruct`.
- Questions: all 7,663 MIRAGE questions (MedQA, MedMCQA, PubMedQA*, BioASQ-Y/N, MMLU-Med), no retrieval; 2,349
  validation and 5,314 test by a fixed hash of the question id.
- Answers: every model answered every question twice, in two question orders; vLLM 0.32, greedy, JSON-constrained
  to one option letter, max 3,072 new tokens. Correct only if both runs are right.
- Router: `jaredpalmer/kev-9b` (main `db029f08`, Kev 1.0 weights) on `Qwen/Qwen3.5-9B-Base` (`68c46c4b`), zero-shot,
  calibrated temperature as shipped. Per test question, one `noul` per model: "Will the model described below
  answer this question correctly?" with the model's card: size, reasoning or not, training data, inputs and
  outputs, specialty, and its accuracy per dataset on the **validation** split only. Kev picks the highest
  probability.

## Results (test split, 5,314 questions)

| | Pooled | MedQA | MedMCQA | PubMedQA | BioASQ | MMLU-Med |
|---|---:|---:|---:|---:|---:|---:|
| **Kev routing** | **0.543** | 0.553 | 0.507 | 0.223 | 0.696 | 0.723 |
| Best single = merged MediPhi-Instruct | 0.576 | 0.569 | 0.532 | 0.398 | 0.740 | 0.734 |
| MediPhi-Guidelines | 0.541 | 0.560 | 0.499 | 0.240 | 0.717 | 0.714 |
| MediPhi-Clinical | 0.537 | 0.524 | 0.503 | 0.237 | 0.700 | 0.715 |
| MediPhi-MedWiki | 0.535 | 0.542 | 0.493 | 0.223 | 0.703 | 0.726 |
| MediPhi-MedCode | 0.529 | 0.512 | 0.484 | 0.326 | 0.700 | 0.713 |
| MediPhi-PubMed | 0.515 | 0.566 | 0.463 | 0.208 | 0.691 | 0.689 |
| Hindsight best per question (not achievable) | 0.741 | 0.775 | 0.712 | 0.513 | 0.843 | 0.854 |

Pre-registered contrasts (paired bootstrap within task, 10,000 samples): Kev − best single −0.033 (−0.044 to
−0.022); Kev − merged, the same model here, −0.033 (−0.044 to −0.022).

## Why it fails

1. **The merged model dominates.** It is at or near the top on every dataset and the five experts sit within
   three points of each other; specialties barely show (MedCode on PubMedQA, 0.326, is the one standout). There is
   little real specialist signal to route on.
2. **Kev cannot tell the models apart on a given question.** Its probabilities track question difficulty (AUC 0.67
   for "this model is right" across all question-model pairs) but, on the 2,161 questions where the models
   disagree, its ranking of which model is right is at chance (mean within-question AUC 0.506).
3. **Kev follows the card's wording, not its numbers.** It sent 55% of questions to MedWiki ("general medical
   knowledge"), 20% to the merged model, 13% to PubMed. On PubMedQA it mostly chose the PubMed expert, the worst
   model there (0.208 vs 0.398), despite the validation scores on the cards showing this.
4. **Much of the hindsight ceiling is noise.** Experts change 7–12% of their answers between two identical runs
   (merged model 4%), so the 0.741 ceiling overstates what any router could get.

## Deviations from the pre-registration

- **UltraMedical-8B dropped from the pool.** 20 of 100 smoke-test answers hit the token cap and the deadline did
  not allow a fix; the pool is the six MediPhi models.
- **Hardware split.** MediPhi-PubMed, -Clinical and -MedWiki ran on the Blackwell host (GPU 0 only; GPU 1 was in
  use by another user). Blackwell's shared disk then filled with other users' data, so -Guidelines, -MedCode and
  the merged model ran on the RTX 4090 (after waiting ~4 hours for another user's job to release that GPU). Each
  model's two runs are on one machine; Kev ran on the RTX 4090.
- **Truncation.** MediPhi-PubMed hit the 3,072-token cap on 3.8% of answers (counted wrong, as pre-registered);
  all others ≤0.3%.
- Kev requests ran two at a time (four at a time ran the 24 GB GPU out of memory with Kev's unfused kernels).
- One disk incident: a model push briefly filled Blackwell's shared disk; our partial copy was removed within
  minutes and the one affected run (MediPhi-Guidelines) was redone on the RTX host.

## Scope

Exam-style multiple-choice questions, one model family whose experts differ only by a 10% merge, zero-shot
routing from cards. Not tested: a pool with genuinely different strengths, a fine-tuned router (the cards'
validation scores could become training labels), or the disclosure decisions the gateway is for.

## Files

Code: `scripts/pilot_*.py`, `scripts/pilot_*.sh`. Raw answers, cards, Kev outputs and the scored result:
`~/stage/pilot/` on the laptop (`answers/`, `cards.json`, `kev_mediphi.jsonl`, `result_mediphi.json`).
LLMRouterBench pilot: `~/stage/lrb/pilot/` (`cards.json`, `kev.jsonl`, `result.json`).

## Pilot 2: LLMRouterBench (20 general 7–9B models, MedQA, their released single-run answers)

917 test questions (356 validation). Best single model on validation: DeepSeek-R1-0528-Qwen3-8B (validation 0.846,
test 0.805). Kev routing: test **0.805**; Kev − best single **0.000 (95% CI 0.000 to 0.000)**; verdict **DOES NOT
WORK** (no gain). Kev chose DeepSeek-R1-0528-Qwen3-8B for 98.3% of questions and Llama-3.1-8B-UltraMedical for 1.7%,
where the two were equally right. Hindsight best per question: 0.986 (one run per model, so inflated by lucky
answers).

Here the best model's validation score stood well clear of the rest (0.846 vs 0.792 for the runner-up), and Kev
followed the score; in the MediPhi pool the scores were close (0.588 vs ~0.53) and Kev followed the specialty
wording instead. In neither pool did it pick per-question winners.

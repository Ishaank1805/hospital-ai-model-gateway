# Specialist routing pilot: pre-registration

Fixed on 2026-10-29, before any model answer or Kev output exists. Plan: `SYSTEM.md` 6.4.

## Question

Can Kev, given only a card describing each model, route medical multiple-choice questions to the model that
answers them correctly better than always using one model?

## Pilot 1: MediPhi specialists (our runs)

- Pool (7): `microsoft/MediPhi-PubMed`, `-Clinical`, `-MedWiki`, `-Guidelines`, `-MedCode` (five experts on one
  Phi-3.5-mini base), the merged `microsoft/MediPhi-Instruct`, and `TsinghuaC3I/Llama-3.1-8B-UltraMedical`.
- Questions: all 7,663 MIRAGE questions (MedQA 1,273, MedMCQA 4,183, PubMedQA* 500, BioASQ-Y/N 618, MMLU-Med
  1,089), no retrieval.
- Answering: every model answers every question twice, in two different question orders (seeds 1 and 2), with the
  same prompt: the repaired prompt from `scripts/rag_reader_fix.py` (`vikesh/exp/rag-reader-fix`, commit
  `e393612`), no documents, output constrained by vLLM to JSON whose answer is one of the question's option letters.
  Greedy, max 3,072 new tokens. Truncated or unparsed answers count as wrong.
- Correct: a model is correct on a question only if both runs give the gold letter.
- Split: per task, 30% validation and 70% test by a fixed hash of the question id (`scripts/pilot_questions.py`).
- Cards: size, reasoning model or not, training data, inputs and outputs, specialty, and validation accuracy per
  task. No test-split number ever reaches a card.
- Kev: `jaredpalmer/kev-9b` (on `Qwen/Qwen3.5-9B-Base`), zero-shot, served by `kev.serve` with its fitted
  temperature. Per test question, one request whose state is the question and options, with one `noul` question
  per model: "Will the model described below answer this question correctly?" plus that model's card. Kev picks
  the model with the highest probability; ties go to the first model in pool order.

### Decision rule

Primary metric: accuracy on the pooled test split (all five tasks, each question weighted equally) of the model
Kev picks, using the both-runs correctness above.

Baselines: (1) best single model, the pool model with the highest pooled validation accuracy; (2) the merged
`MediPhi-Instruct`. Paired bootstrap over test questions, resampled within task, 10,000 samples, seed 20261029.

- WORKS: Kev minus each baseline has a 95% interval whose lower end is above 0, for both baselines.
- DOES NOT WORK: otherwise. If Kev's interval against the best single model lies entirely below 0, report
  "routing hurts".

Also reported, not part of the rule: macro accuracy over tasks, per-task accuracy, the hindsight best model per
question (oracle), the share of questions where the two runs disagree, truncation rates, and Kev's choice
distribution.

## Pilot 2: LLMRouterBench (existing results)

- Pool: the 20 models of LLMRouterBench's performance pool, MedQA (1,273 questions), their released single-run
  correctness (`bench-release.tar.gz`, `NPULH/LLMRouterBench`).
- Same split rule (30/70 by hashed id), same card fields (validation accuracy on MedQA only), same Kev setup and
  the same decision rule against the best single model (no merged baseline exists here).
- Limit: one run per model, so run-to-run noise is not controlled.

## Hardware and conduct

Blackwell: one GPU only, the five experts. RTX 4090: the merged model, UltraMedical and Kev. Files only under
our own folders (`~/w` on Blackwell, `/data/vikesh` on the RTX host); no other users' processes or files touched.

# LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing
- Citation: Hao Li et al., ACL Findings 2026 (venue per GitHub About), arXiv:2601.07206v1, 12 Jan 2026. https://arxiv.org/abs/2601.07206. Full text read from https://arxiv.org/html/2601.07206 (WebFetch gave only a summary, so I read a downloaded copy of the same HTML). Not read in full: Tables 4 to 6 (spot-checked) and the references.

## Problem and main claim
Routing sends each query to one model from an ensemble. The authors release 21 datasets, 33 models and 10 routing baselines. Main claim: models are complementary, but most routers perform alike, and several, including OpenRouter, do not beat the Best Single model. A large Oracle gap remains, mostly from missed correct models (Abstract, Section 1).

## Setup
- Performance pool: 20 models of about 7B to 9B, 15 datasets, 11,480 prompts (Table 2). Cost pool: 13 flagship models, 10 datasets, 12,446 prompts (Table 2).
- Performance pool models (Table 7): DH-Llama3-it, DS-Qwen3, DS-Qwen, Fin-R1, GLM-Z1, Intern-S1-mini, Llama-3.1-it, UltraMedical, Llama-Nemo, MiMo-RL, MiniCPM, NVIDIA-Nemo, OpenThinker, Qwen-Coder, Qwen3-8B, Cogito-v1, Gemma-2-it, Glm-4-chat, Granite-3.3-it, Internlm3-it.
- Cost pool models (Table 8): Claude-v4, Gemini-Flash, Gemini-Pro, GPT-5-Chat, GPT-5, Qwen3-235B, Qwen3-Thinking, DeepSeek-V3, DS-V3.1-Tms, DeepSeek-R1, GLM-4.6, Kimi-K2, Intern-S1.
- Performance datasets (Table 9, prompts): AIME 60, MATH500 500, MathBench 150, MBPP 974, HumanEval 164, LiveCodeBench 1055, KORBench 1250, Knights and Knaves 700, BBH 1080, MMLU-Pro 1000, GPQA 198, FinQA 1147, MedQA 1273, EmoryNLP 697, MELD 1232.
- Cost datasets (Table 9): AIME 60, LiveMathBench 121, LiveCodeBench 1055, SWE-Bench 500, GPQA 198, HLE 2158, MMLU-Pro 3000, SimpleQA 4326, ArenaHard 750, tau2-Bench 278. Four overlap, so 21 unique.
- Scoring: accuracy, except Pass@1 for code, success rate for tau2-Bench, and LLM judges for HLE, SimpleQA and ArenaHard (Table 9).
- MedQA: 1,273 prompts, Knowledge category, accuracy, 0-shot, performance pool only (Table 9; Table 11 column MQA). The MedQA variant and answer extraction are not described (observed).
- Generation: temperature 0.2, top_p 1.0. Failed calls are retried 10 times, then scored 0 (Appendix B.1).
- Cost uses per-1M-token input and output prices (Table 8). The formula is not stated (observed). API spend $2,771.84 and 1K A800 GPU hours (Table 2).
- Runs: 70/30 split, five seeds (42, 999, 2024, 2025, 3407) (Appendix B.2).

## Method
Adaptors keep one train/test split per seed (Section 3.3). Metrics are AvgAcc, Gain@R and Gain@B (over Random Router and Best Single), Gap@O (to Oracle), PerfGain, CostSave (cost cut at Best Single accuracy), and ParetoDist (Section 3.4). Oracle picks a correct model when one exists, at minimum cost. Nine routing methods are evaluated (RouterDC, EmbedLLM, MODEL-SAT, GraphRouter, Avengers, HybridLLM, FrugalGPT, RouteLLM, Avengers-Pro), plus OpenRouter.

## Results
Performance pool (Table 11, five-seed averages). Best Single is Qwen3-8B at 68.01 (observed: highest model average, not named in the text). Avengers 71.94, MODEL-SAT 71.88, EmbedLLM 71.24, GraphRouter 70.29, RouterDC 61.33. Dataset Oracle 73.10, Oracle 91.64, Random Router 48.79. On the 410 queries where at most three models are correct (11.9% of the test set), Avengers and EmbedLLM reach 24.6% and 23.2% (Section 4.2.1). Embedding swaps move GraphRouter from 68.05 to 70.29, which the paper calls not significant (Table 10).

Cost pool (Table 12). Best Single is GPT-5 at 65.96 (observed; Section 4.2.2 agrees). The text reports "up to a 4% average accuracy gain" and "up to a 31.7% cost reduction" for top routers matching Best Single, and OpenRouter at -24.7% (Section 4.2.2, Figure 7). Table 12 values: Avengers-Pro (α=1.00) 68.58, GraphRouter PF 67.79, RouteLLM 67.67, FrugalGPT 59.71, OpenRouter 49.67, Dataset Oracle 69.16, Oracle 85.66. From Table 13 averages (observed), Avengers-Pro (α=0.65) costs 87.34 against GPT-5's 125.60 at 66.21 accuracy, a 30.5% cut. The text's 31.7% uses α=0.62, which is not tabulated, so I could not verify it.
Not reported: a kNN baseline, run-to-run noise over generations (no spread in the tables), and paraphrase robustness. Figures 6 and 8 hold the pool-size and ParetoDist results.

## Data and code availability
The code at github.com/ynulihao/LLMRouterBench is public with an MIT badge and ships pre-collected results as bench-release.tar.gz (verified via WebFetch). The Hugging Face dataset NPULH/LLMRouterBench exists at 1.28 GB, with no dataset card and no stated license. Archive versus tables is unchecked.

## Limitations
The authors note incomplete router coverage, no domain-specific, long-context or multimodal tasks, and approximate latency (Limitations).

Observed:
- Totals disagree. Prompts sum to 23,926 (text: 23,945). Instances sum to 391,120 (text: 391,645, below the abstract's "over 400K").
- Table 4 and Table 11 differ: Qwen3-8B AIME is 76.67 vs 73.33.
- Avengers-Pro configurations are 101 in Appendix B.3 but 21 in the Table 12 caption.
- One generation per query, with no repeats described.

## Relevance to our project
Reuse:
- Oracle and CostSave. Our analogue is the cheapest (model, disclosure level) pair a grader marks correct, and the largest disclosure cut that keeps accuracy at the always-full-note level.
- The simple-baseline check. Compare each router first to always-cloud with the full note and to always-local. The paper warns that several routers fail to beat Best Single.
- ParetoDist, once a privacy axis is added.
- The released per-model outputs, for offline router tests with no API spend.
- MedQA as a sanity check. UltraMedical scores 69.63 and DS-Qwen3 79.90 (Table 11), so a medical fine-tune is not automatically the local pick.

Warnings:
- The paper has no privacy term. Disclosure must be a hard gate applied before scoring. As a weight, a privacy failure becomes one more penalty.
- If the Oracle uses full-note answers, cloud models look correct more often. Build the Oracle label set per disclosure level.
- One generation per query makes the labels noisy. Our 10% answer-change rate would flow into Oracle and Gap@O. Run several generations per model and disclosure level, and report the spread.
- A failed call scores 0 in the paper. In the gateway, failures must be a separate outcome, or routing drifts away from whichever model fails most.
- No benchmark domain is clinical. Redaction and minimization are paraphrase-like changes to the same note, so the robustness test is ours to build.

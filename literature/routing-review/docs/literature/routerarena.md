# RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers
- Citation: Yifan Lu, Rixin Liu, Jiayi Yuan, Xingqi Cui, Shenrun Zhang, Hongyi Liu, Jiarong Xing. ICLR 2026. arXiv id not given. Project page https://routeworks.github.io/. Read in full from extracted PDF text. Table 2 is blank in extraction. The project page fetch returned only a title, so code and data claims come from the paper.

## Problem and main claim
The authors release 8,400 queries and a live leaderboard scoring 12 routers on accuracy, cost, routing optimality, robustness, and latency (Abstract, Sections 1 and 4). The main claim is that no router leads on every metric, and routers over-rely on strong models when a cheaper model would be correct (Sections 6.2, 6.5, 8).

## Setup
- Routers: 3 commercial (NotDiamond, Azure-Router, GPT-5) and 9 open-source (Figure 1).
- Dataset: 8,400 queries from 23 source datasets, 9 Dewey domains (religion excluded), 44 categories (Section 3). DeepSeek-V3.1 labeled Bloom levels as judge.
- Difficulty: share of 42 models answering correctly. Hard is 0 to 4 of 42, medium 5 to 19, easy 20 or more (Section 3).
- Correctness: multiple-choice letter answer (Appendix D.2). The answer-matching rule is not described.
- Cost: input tokens times input price plus output tokens times output price (Section 4), using API prices or Together.ai tier prices for self-hosted models (Table 9).
- Subsets: 420 queries (5%) for robustness (Appendix G). 100 queries from LongBench-v2 (Appendix E).
- Number of runs: not reported. No seeds, repeats, or variance.

## Method
Routing optimality has three parts (Section 4): optimal selection ratio (share of queries where the router picks the cheapest correct model), optimal accuracy ratio, and optimal cost ratio. Robustness is the share of queries whose selection stays the same under paraphrase, grammar, synonym, and typo perturbations. Arena Score is a weighted harmonic mean of accuracy and log2-normalized cost, with beta = 0.1 by default (Section 5.1).

## Results
- Best single model: gpt-5 at 74.04% (Table 5), or 74.0% at $14.02 per 1k queries (Table 6). It also serves as the always-strongest baseline.
- Oracle: 90.89% (Figure 6). The pool behind it is not stated.
- Simple baselines: KNN 58.7% at $4.27 per 1k; MLP 61.6% at $4.83 (Table 6). Per-task static table: not reported.
- Arena Score, beta = 0.1: MIRT-BERT 67.3, Azure-Router 66.4, CARROT 63.9, vLLM-SR 63.8, GPT-5 62.7 (Figure 1; Appendix H).
- Cost at fixed quality: vLLM-SR and CARROT give "roughly 35% lower cost with under 2% accuracy degradation" against each router's own best model (Section 6.2, Figure 7). Observed: Azure-Router vs GPT-5 (Table 6) is about 26 times cheaper for 5.9 points less accuracy.
- Long-context (Table 7): GPT-5 71% at $45.70; Azure-Router 67% at $9.54.
- Robustness (Figure 9): RouteLLM 100.00%, GraphRouter 94.29%, vLLM-SR 35.00%.
- Run-to-run noise: not reported. The six-metric ranking (Table 2) is blank in extraction, so overall ranks are unverified.

## Data and code availability
The Reproducibility Statement says the dataset, framework, and code "will be made publicly available." The abstract gives https://routeworks.github.io/. The project page fetch returned only a title, so no repository, download link, size, or license is confirmed.

## Limitations
Some commercial routers hide selections, so some metrics cannot be measured (Section 5.2). Labels come from an LLM judge, and sources may carry bias (Ethics statement).

Observed:
- Table 6 overall accuracy and the Appendix H accuracy column disagree: RouteLLM 47.0 vs 0.6224, NotDiamond 68.0 vs 0.6651. Not explained.
- Table 6 overall GPT-5 at 74.0% cannot be a weighted average of its band scores (95.1, 68.6, 27.5) with the Figure 3 shares (23.4, 47.5, 29.1), under any assignment of shares to bands. The highest possible average is about 71.6.
- Section 6.3 says GPT-5 is highest at every difficulty level. Table 6 easy column has MIRT-BERT at 95.9% and vLLM-SR at 95.3%, both above GPT-5 at 95.1%.
- Single runs. At about 67% accuracy on 8,400 queries, sampling error alone is about plus or minus 1 point, so rank gaps under 1 point, such as CARROT 63.9 vs vLLM-SR 63.8, are not established by one run.
- Table 7 uses 100 queries, a 95% interval of about plus or minus 9 points. The text calls them long-context, but Appendix E says short and medium length.

## Relevance to our project
Reuse:
- Optimality metrics. For each request, find the cheapest option (local model, cloud model, or specialist tool) that a clinical grader marks correct. The optimal selection ratio then measures over-escalation to cloud.
- Pool-agreement difficulty, banded with the Section 3 cutoffs, to label which clinical requests a local model can answer.
- Deferral curve with budget masking (Figure 6), swept over the local-cloud threshold and then over disclosure level.
- Robustness protocol, with our variants being disclosure levels of the same note.
- Cost formula and Table 9 as a template. Our local cost is hardware, which the paper does not price.

Warnings for the gateway (observed):
- Do not put disclosure into the weighted score. Arena Score trades accuracy against cost through beta, so a privacy violation would become one more penalty. Apply the disclosure policy as a hard gate before scoring.
- Do not run the framework on real notes. It sends queries to commercial endpoints and cloud APIs. Use synthetic or de-identified notes only.
- Measure repeat-run noise first. The paper reports single runs, and our 10% answer-change rate exceeds several gaps the leaderboard separates.
- Perturbations are deliberately extreme ("intense, obvious, and aggressive"). Redaction is milder and needs its own variant set.
- KNN and MLP are RouterBench-trained and not retrained (Section 6.1), so they measure transfer, not fit to clinical notes.
- Over-reliance on the strongest model (Section 6.2) is the paper's main failure. For us, that model is the cloud model receiving the full note, a disclosure failure too.

# RouterBench: A Benchmark for Multi-LLM Routing System

- Citation: Qitian Jason Hu, Jacob Bieker, Xiuyu Li, Nan Jiang, Benjamin Keigwin, Gaurav Ranganath, Kurt Keutzer, Shriyash Kaustubh Upadhyay. arXiv preprint arXiv:2403.12031v2 (28 Mar 2024), cs.LG. No venue named. URLs: https://arxiv.org/abs/2403.12031, https://arxiv.org/html/2403.12031v2, https://huggingface.co/datasets/withmartian/routerbench, https://github.com/withmartian/routerbench.
- Full text read: yes (arXiv HTML, all sections and appendices). Figure images x4, x5, x6 viewed; figure values below are printed labels I read from them.

## Problem and main claim

Routers pick one LLM per prompt to trade quality against dollar cost, and no shared benchmark existed. RouterBench releases pre-generated outputs, correctness and cost for 11 LLMs on 7 public tasks plus a RAG set, so routers can be tested offline. It also defines a cost-quality metric, AIQ. Claim: API costs for comparable quality "can routinely vary by factors of $2$ - $5\times$" (Sec. 1, contribution 3). KNN and MLP routers do not significantly beat the "Zero router" baseline (Sec. 5.3).

## Setup

Models (Sec. 4.3; data column names in brackets). Eleven LLMs cover the 7 non-RAG tasks. Open: WizardLM-13B, Mistral-7B, Mixtral-8x7B, Code Llama-34B, Yi-34B, Llama-70B [meta/llama-2-70b-chat]. Proprietary: GPT-3.5 [gpt-3.5-turbo-1106], GPT-4 [gpt-4-1106-preview], Claude-instant-v1, Claude-v1, Claude-v2. RAG only: You.com API, sonar-small-online, sonar-medium-online.

Tasks (Sec. 4.2, App. A.2). MMLU, HellaSwag, Winogrande, ARC-Challenge, GSM8K (5-shot); MBPP, MT-Bench (0-shot); plus 800 RAG queries (0-shot). Text only. Totals: 405,467 samples, 64 tasks (Sec. 4.3).

Scoring (App. A.4). Exact match for MMLU, HellaSwag, GSM8K, ARC, Winogrande; GPT-4 judge for MBPP, MT-Bench, RAG. Cost (App. A.1): API prices for proprietary models, Together AI for open models.

## Method

- Predictive routers (Sec. 5.1). Per task, KNN or MLP predicts each model's quality P_ij; the router maximises lambda times P_ij minus cost_j. 70/30 split per task; MT-Bench excluded.
- Cascade (Sec. 5.2). Models sorted by cost; a judge with error rate epsilon accepts or passes each output. The base judge is an oracle.
- Zero router (Sec. 3.2). Non-decreasing convex hull of the model points, mixed without learning.
- AIQ (Sec. 3.3). Area under a router's convex hull over a shared cost range, normalised by that range.
- Oracle (Sec. 4.4). Always the best model; ties go to the cheapest.

## Results

Table 1 (App. A.5) gives per-task perf and cost for all models. The best single model and Oracle below are my selection from that table. Cost units are not stated in Table 1; the Fig. 4 axis reads "Total Cost ($)".

| Task | Best single model (perf, cost) | Oracle (perf, cost) |
|---|---|---|
| MMLU | GPT-4: 0.828, 4.086 | 0.957, 0.297 |
| MT-Bench | GPT-4: 0.971, 0.721 | 0.996, 0.052 |
| MBPP | GPT-4: 0.682, 1.235 | 0.899, 0.041 |
| HellaSwag | Yi 34B: 0.931, 1.938 | 0.994, 0.860 |
| Winogrande | GPT-4: 0.858, 1.346 | 1.0, 0.042 |
| GSM8K | Claude-v2: 0.664, 13.49 | 0.748, 1.282 |
| ARC-Challenge | GPT-4: 0.921, 2.286 | 0.977, 0.091 |

AIQ values are printed on plots only. Fig. 4, predictive routers (image x5): MMLU Zero 0.763, KNN 0.773, MLP 0.769; ARC Zero 0.877, KNN 0.871, MLP 0.875; MBPP Zero 0.660, KNN 0.644, MLP 0.642; HellaSwag 0.588 for all three; Winogrande Zero 0.778, KNN 0.780, MLP 0.778; GSM8K Zero 0.632, KNN 0.632, MLP 0.623. Fig. 5, cascade at error 0 (image x6): MMLU Zero 0.763 vs cascade 0.901; MBPP 0.660 vs 0.862; GSM8K 0.628 vs 0.680.

Text: routers match the best individual LLM "with lower or similar costs", but "none of the routing algorithms significantly outperform the baseline Zero router" (Sec. 5.3). Cascade performance "may deteriorate rapidly, particularly when the error rate exceeds $0.2$" (Sec. 5.3). Fig. 3 (right; image x4): GPT-4 is the oracle choice for 0.00 to 0.12 of prompts per task; Mistral-7B for 0.66 of ARC-Challenge.

Cost savings at fixed quality are not computed. RAG results (Sec. 5.4, Fig. 6) were not read.

## Data and code availability

- Code: github.com/withmartian/routerbench, MIT (GitHub API). New inference needs the Martian gateway.
- Data: huggingface.co/datasets/withmartian/routerbench. No dataset licence on the card. Files: routerbench_0shot.pkl (99,567,659 bytes), routerbench_5shot.pkl (171,091,324 bytes), routerbench_raw.pkl (1,198,134,681 bytes); pandas DataFrame pickles.
- The 0-shot file loads to 36,497 rows and 37 columns: sample_id, prompt, eval_name, one performance column per model, per-model model_response and total_cost, and oracle_model_to_route_to (observed; allow-list unpickler). A per-model summary was then blocked by a permission check, so Table 1 was not reproduced from data. 5-shot and raw files were not parsed.
- Card says "over 30000 prompts" and "11 different LLMs" (observed; paper says 405,467 samples).
- Medical content: no task is medical; MMLU contains medical subjects. A byte-level scan of the 0-shot file (approximate) found distinct IDs: clinical-knowledge 265, professional-medicine 272, college-medicine 173, anatomy 135, medical-genetics 100 (total 945). No MedQA, MedMCQA or PubMedQA IDs (observed).
- The 0-shot file also has tasks absent from the paper, such as Chinese poetry, bias_detection and consensus_summary (observed).

## Limitations

Stated (Sec. 6): only performance and dollar cost; no latency. Only predictive and cascade routers. RAG limited to retrieval-capable models. No domain-specific tasks. Appendix C: Claude 2 often declines when uncertain.

Observed:
- Paper counts disagree: Sec. 4.3 says "14 different LLMs" and "covering 11 models"; Sec. 6 says "seven datasets" where the abstract says eight.
- GSM8K zero-router AIQ reads 0.632 in Fig. 4 and 0.628 in Fig. 5 (my reading of low-resolution labels).
- Fig. 4 caption says "the optimal results are displayed", so hyperparameters look chosen on displayed test results.
- The Oracle is unattainable; its cost is not a deployable cost.

## Relevance to our project

Reuse:
- Offline evaluation: store each candidate's output, correctness and cost per request, then simulate routers without new inference. Our gateway can add disclosure level (full, redacted, minimized) as candidate arms with quality, cost and privacy scores.
- Baselines: Oracle (labelled unattainable), best single model per task (our analogue: always-cloud with full disclosure), Zero router, KNN predictive router.
- AIQ-style area reporting, alongside quality at a fixed budget. AIQ alone hides where privacy constraints bind.

Warnings:
- The cascade's error-0 judge is an oracle. A clinical judge needs clinician validation; the paper shows degradation above 0.2 error.
- Refusals count as failures here. Our gateway must define abstention explicitly.
- MMLU medical subjects are exam questions, not clinical notes. We need our own benchmark.
- GPT-4 judges are unvalidated for clinical text, and there is no privacy or latency axis.

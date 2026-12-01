# Most of the LLM Routing Gap Is Task Type

- Citation: Janghoon Lee (Redrob). arXiv:2608.23023v2 [cs.CL], 25 Aug 2026. Preprint, no venue. URL: https://arxiv.org/abs/2608.23023
- Full text: yes, from the local extraction /tmp/rpdf/tasktype.txt. Tables 5, 8, 9 and 10 are garbled there, so figures come from body text or Tables 3, 4, 6 and 7.

## Problem and main claim

Per-query routers fall well short of the oracle, and some lose to always calling the strongest model [6, 7]. On a 14-model matrix, most of the gap is task type: one fixed model per task type recovers 21 of 29 items (72.4%) under the both-run rule, and language adds 2. The 6 items left sit below both noise references, so a small accuracy edge does not show that routing helped.

## Setup

- Models: 14, all through one OpenRouter gateway, snapshot 2026-08-21 (Table 1).
- Items: 294 = 7 task types × 3 languages (Korean, English, Hindi) × 14 items. Sources (Table 2): knowledge (MMLU-ProX), math (MGSM), instruction (IFEval), tool calls and abstention (BFCL v4), coding (LiveCodeBench), extraction (14 in-house documents).
- Scoring: rule-based and binary, no judge. Failed or capped outputs score 0 (§2.4, §7.6).
- Cost and runs: gateway-billed usage.cost, no catalog prices (§2.5). Two executions of all 4,116 model-item cells at temperature 0 and seed 42.

## Method

- Oracle: an item counts if any model answers it correctly. Best single model: the model with the most correct items.
- Both-run rule (main estimate): correct in both executions. Single-run rule: one execution.
- Decomposition: each group (language, task type, task-by-language cell) gets its best model on the same items.
- Adopted policy: one model per task-by-language cell (21 cells), chosen by both-run accuracy, cost as tie-break, plus an "unsigned-margin tie rule" added after results were visible (§6.1).
- Noise reading: a difference at or below 3.06% of items or 5.37% of cells is unresolved (§3.2).
- Gate: a pre-scoring 5-point oracle margin for building a learned router. It passed, and none was built (§4.1).

## Results

| Policy | Both-run correct (of 294) | Billed cost per run |
|---|---|---|
| Oracle (hindsight) | 274 | not reported |
| Best single model (Claude Opus 5) | 245 | $7.688898 |
| Language-only argmax | 248 | not reported |
| Task-type-only argmax | 266 | not reported |
| Task×language argmax | 268 | not reported |
| Adopted static lookup | 262 | $3.332910 |
| All-coding-Grok variant | 259 | $0.507669 |

- Gap: 29 items, 9.86 points (§4.1). Seven scoring variants give 7.3 to 10.5 points (Table 3).
- Shares: task type covers 21 of 29 items (72.4%) both-run and 19 of 31 (61.3%) on run A. Of the 8 items left inside a task type, 7 are coding (§4.3).
- Leader: five different models top ten scoring rules (§5). Under the main rule, Opus 5 leads by one item (§5.1).
- Lookup against Opus 5: +17 items (5.78%) and $4.355988 cheaper per run, 56.7% of Opus's bill (§6.4), both in-sample.
- Noise: 221 of 4,116 cells flip (5.37%). Billed matrix cost moves 3.81% between runs. Per-model flips range from 0 to 32 of 294 (§3.1, §7.9).
- Not reported: learned router (none built), kNN, cost savings at fixed quality, held-out split, paraphrase robustness, confidence intervals.

## Data and code availability

Source datasets are public and pinned by revision hash (Tables 2, 12). The in-house extraction set is not released. The 98-item ledger is committed by SHA-256 903af87e..., but neither it nor the label matrix accompanies v2. No code repository appears in the text (observed).

## Limitations

Stated by the author:

- Lookup and argmax selections are fitted and scored on the same 294 items (§7.1).
- The tie rule was chosen with results visible. Applied uniformly, it costs 5 items (§6.2).
- Task type and source are one partition, so task kind cannot be separated from corpus (§7.2).
- Fourteen items per cell is too few for per-cell claims. Coding has no contamination control (§7.3, §7.4).
- The noise floor rests on two runs, and scoring is rule-checkable only (§7.9, §7.6).

Observed:

- The 5-point gate sits numerically below the 5.37% flip rate, though the units differ (observed).
- The 17-item margin has no confidence interval and rests on one pair of runs (observed).

## Relevance to our project

Our gateway picks model and disclosure level per request. What we can reuse:

- Noise floor. The paper's flip rate is 5.37% pooled and up to 10.88% per model. Our roughly 10% is one local model on greedy vLLM, at the top of their per-model range (observed). Count 1 to 0 and 0 to 1 flips separately, and treat route gaps near 10 points as unreadable from one run.
- Both-run scoring for route choice. It rewards determinism: Gemini 3.7 Flash ranks well with zero flips (§5.2). A deterministic leak is still a leak, so pair it with a disclosure check.
- Baselines before any learned router: best single route, hindsight oracle, and a static table keyed on request features. The paper's question, how much of the gap is visible in the request, is ours.
- Abstention scoring: correct when no tool call is made (§2.2), which maps onto our send-nothing-to-cloud case.
- Billed cost from the gateway, not price tables. One policy moved 14.79% between runs (§7.7).

What the paper warns against:
- Fitting and scoring a table on the same notes. Split ours into selection and frozen held-out sets first.
- Keying the table on source, which here equals task type. In our data a template or hospital could play that role.
- Using rule-checkable accuracy as the disclosure objective. Leakage needs its own metric.
- Reading the Korean and Hindi axis as native clinical text, when those items are translations of English.
- Comparing item rates with cell rates. The paper flags its 5.78% against 5.37% as unlike denominators, so use one denominator.

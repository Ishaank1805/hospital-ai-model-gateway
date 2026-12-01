# Accuracy vs. Disclosure Trade-off Curve (LOCAL)

Evaluation following **SYSTEM.md §6.1** sweeping disclosure token budgets against two dumb baselines:
- **Learned Selector**: PubMedBERT Task Selector
- **Random Sentences**: Uniform random sentence sampling (matched budget)
- **Lead Sentences**: Prefix / lead sentences in note order (matched budget)

## 1. Overall Curve Summary

| Budget     | Policy           |   Avg Tokens |   Disclosure Ratio |   Token F1 |   Entity Recall (%) |   ROUGE-L |
|:-----------|:-----------------|-------------:|-------------------:|-----------:|--------------------:|----------:|
| Full Note  | Full Note        |        381.3 |             1      |     0.554  |               61.35 |    0.565  |
| Budget-64  | Learned Selector |         54.3 |             0.154  |     0.4849 |               51.82 |    0.4855 |
| Budget-64  | Lead Sentences   |         36.9 |             0.1065 |     0.2875 |               32.8  |    0.2809 |
| Budget-64  | Random Sentences |         53.2 |             0.1503 |     0.3433 |               38.36 |    0.3303 |
| Budget-128 | Learned Selector |         91.5 |             0.2581 |     0.5269 |               57.85 |    0.5407 |
| Budget-128 | Lead Sentences   |         75.3 |             0.2146 |     0.3114 |               36.19 |    0.3077 |
| Budget-128 | Random Sentences |         89.7 |             0.2531 |     0.3796 |               42.57 |    0.3751 |
| Budget-192 | Learned Selector |        103.6 |             0.2874 |     0.5325 |               58.76 |    0.5465 |
| Budget-192 | Lead Sentences   |         86.9 |             0.2426 |     0.322  |               37.27 |    0.3186 |
| Budget-192 | Random Sentences |        101.9 |             0.2822 |     0.3807 |               43.21 |    0.3771 |
| Budget-256 | Learned Selector |        105.2 |             0.2907 |     0.5342 |               59    |    0.5488 |
| Budget-256 | Lead Sentences   |         88.5 |             0.2459 |     0.3239 |               37.58 |    0.3205 |
| Budget-256 | Random Sentences |        105.2 |             0.2902 |     0.3914 |               45.14 |    0.3891 |
| Budget-384 | Learned Selector |        105.2 |             0.2907 |     0.5342 |               59    |    0.5488 |
| Budget-384 | Lead Sentences   |         88.5 |             0.2459 |     0.3239 |               37.58 |    0.3205 |
| Budget-384 | Random Sentences |        104.3 |             0.2873 |     0.3848 |               43.17 |    0.3838 |

## 2. Hypothesis Verification: Selector vs. Baselines

| Budget     |   Tokens |   Selector F1 |   Random F1 | Diff vs Random [95% CI]    |   Beats Random (p) |   Lead F1 | Diff vs Lead [95% CI]      | Diff vs Full [95% CI]      |
|:-----------|---------:|--------------:|------------:|:---------------------------|-------------------:|----------:|:---------------------------|:---------------------------|
| Budget-64  |     54.3 |        0.4849 |      0.3433 | +0.1416 [+0.1183, +0.1645] |                  1 |    0.2875 | +0.1974 [+0.1760, +0.2183] | -0.0691 [-0.0869, -0.0516] |
| Budget-128 |     91.5 |        0.5269 |      0.3796 | +0.1473 [+0.1267, +0.1679] |                  1 |    0.3114 | +0.2155 [+0.1942, +0.2366] | -0.0271 [-0.0410, -0.0132] |
| Budget-192 |    103.6 |        0.5325 |      0.3807 | +0.1518 [+0.1297, +0.1743] |                  1 |    0.322  | +0.2104 [+0.1894, +0.2317] | -0.0215 [-0.0354, -0.0080] |
| Budget-256 |    105.2 |        0.5342 |      0.3914 | +0.1428 [+0.1227, +0.1633] |                  1 |    0.3239 | +0.2103 [+0.1890, +0.2315] | -0.0198 [-0.0338, -0.0062] |
| Budget-384 |    105.2 |        0.5342 |      0.3848 | +0.1493 [+0.1288, +0.1706] |                  1 |    0.3239 | +0.2103 [+0.1890, +0.2315] | -0.0198 [-0.0338, -0.0062] |

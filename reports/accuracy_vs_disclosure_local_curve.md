# Accuracy vs. Disclosure Trade-off Curve (LOCAL)

Evaluation following **SYSTEM.md §6.1** sweeping disclosure token budgets against two dumb baselines:
- **Learned Selector**: PubMedBERT Task Selector
- **Random Sentences**: Uniform random sentence sampling (matched budget)
- **Lead Sentences**: Prefix / lead sentences in note order (matched budget)

## 1. Overall Curve Summary

| Budget     | Policy           |   Avg Tokens |   Disclosure Ratio |   Token F1 |   Entity Recall (%) |   ROUGE-L |
|:-----------|:-----------------|-------------:|-------------------:|-----------:|--------------------:|----------:|
| Full Note  | Full Note        |        373.7 |             1      |     0.5223 |               56.84 |    0.5318 |
| Budget-64  | Learned Selector |         53.7 |             0.1586 |     0.492  |               52.09 |    0.4829 |
| Budget-64  | Lead Sentences   |         34.2 |             0.1031 |     0.2735 |               31.7  |    0.2687 |
| Budget-64  | Random Sentences |         51.8 |             0.1529 |     0.3521 |               41    |    0.3361 |
| Budget-128 | Learned Selector |         92.9 |             0.2709 |     0.5042 |               55.44 |    0.5036 |
| Budget-128 | Lead Sentences   |         76.2 |             0.2229 |     0.2898 |               34.76 |    0.2847 |
| Budget-128 | Random Sentences |         91.2 |             0.2655 |     0.3477 |               40.92 |    0.3473 |
| Budget-192 | Learned Selector |        110.2 |             0.3128 |     0.5146 |               56.56 |    0.5096 |
| Budget-192 | Lead Sentences   |         90.8 |             0.2567 |     0.2966 |               35.07 |    0.2921 |
| Budget-192 | Random Sentences |        107.7 |             0.3043 |     0.3746 |               43.53 |    0.3722 |
| Budget-256 | Learned Selector |        113.1 |             0.3189 |     0.5169 |               56.8  |    0.5133 |
| Budget-256 | Lead Sentences   |         92.2 |             0.2591 |     0.299  |               35.71 |    0.2933 |
| Budget-256 | Random Sentences |        112.7 |             0.3146 |     0.4169 |               47.21 |    0.4023 |
| Budget-384 | Learned Selector |        113.1 |             0.3189 |     0.5169 |               56.8  |    0.5133 |
| Budget-384 | Lead Sentences   |         92.2 |             0.2591 |     0.299  |               35.71 |    0.2933 |
| Budget-384 | Random Sentences |        110.8 |             0.3115 |     0.3584 |               40.21 |    0.3574 |

## 2. Hypothesis Verification: Selector vs. Baselines

| Budget     |   Tokens |   Selector F1 |   Random F1 | Diff vs Random [95% CI]    |   Beats Random (p) |   Lead F1 | Diff vs Lead [95% CI]      | Diff vs Full [95% CI]      |
|:-----------|---------:|--------------:|------------:|:---------------------------|-------------------:|----------:|:---------------------------|:---------------------------|
| Budget-64  |     53.7 |        0.492  |      0.3521 | +0.1399 [+0.0848, +0.1932] |             1      |    0.2735 | +0.2185 [+0.1654, +0.2755] | -0.0303 [-0.0610, +0.0003] |
| Budget-128 |     92.9 |        0.5042 |      0.3477 | +0.1565 [+0.1067, +0.2056] |             1      |    0.2898 | +0.2144 [+0.1605, +0.2698] | -0.0181 [-0.0450, +0.0089] |
| Budget-192 |    110.2 |        0.5146 |      0.3746 | +0.1399 [+0.0817, +0.2013] |             1      |    0.2966 | +0.2179 [+0.1673, +0.2722] | -0.0077 [-0.0324, +0.0175] |
| Budget-256 |    113.1 |        0.5169 |      0.4169 | +0.1001 [+0.0487, +0.1520] |             0.9999 |    0.299  | +0.2179 [+0.1675, +0.2721] | -0.0053 [-0.0304, +0.0200] |
| Budget-384 |    113.1 |        0.5169 |      0.3584 | +0.1586 [+0.1147, +0.2032] |             1      |    0.299  | +0.2179 [+0.1675, +0.2721] | -0.0053 [-0.0304, +0.0200] |

# Selector comparison: wide − narrow on the fresh test set

**NO DIFFERENCE SHOWN**

Run A `20261107T135532Z-d8e6811-full-wide` (selector wide), run B `20261107T135437Z-d8e6811-full-narrow` (selector narrow), 300 patients paired. Superiority test on SQuAD F1, paired bootstrap within task, 10,000 resamples.

| Metric | Δ (A − B) | 95% CI |
|---|---:|---|
| squad_f1 | -0.005 | -0.017 to +0.006 |
| legacy_f1 | -0.003 | -0.013 to +0.007 |
| entity_recall | -0.005 | -0.019 to +0.008 |

Share of note sent: A 0.280, B 0.272. Full-note answers identical across the two runs: 100% (should be close to 100%, since only the selector differs).

## By patient-ID band (descriptive)

| Band | n | Δ SQuAD F1 | 95% CI |
|---|---:|---:|---|
| IDs 21,097 to 60,000 | 81 | +0.005 | -0.013 to +0.022 |
| IDs 60,001 to 110,000 | 101 | -0.020 | -0.045 to +0.003 |
| IDs above 110,000 | 118 | +0.001 | -0.016 to +0.018 |

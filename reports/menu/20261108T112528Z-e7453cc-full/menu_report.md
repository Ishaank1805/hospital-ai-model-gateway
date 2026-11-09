# Step 3: the certified menu, 20261108T112528Z-e7453cc-full

**VALID**

Reference: qwen2.5-32b-awq with the whole note. Readers treated as local (nothing leaves the hospital): llama3.1-8b, llama3.2-1b, llama3.2-3b, qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b. Candidates are ordered on a third of the calibration patients and certified in that order on the rest, at level 0.0125 per question type (δ = 0.05 split across types), quality target 0.02 F1 against the reference. Reference answers that came back empty: 0. Frozen menu written to `menu-20261109T145720Z.json`.

## The menu

| Question type | Reader | Cut | Local | Share of note sent (calibration) | F1 lost (certification patients) | Candidates certified |
|---|---|---|---|---:|---:|---:|
| patient_fact | qwen2.5-32b-awq | full | no | 1.00 | +0.000 | 0 (fallback) |
| timeline | qwen2.5-32b-awq | full | no | 1.00 | +0.000 | 0 (fallback) |
| relation | qwen2.5-32b-awq | full | no | 1.00 | +0.000 | 0 (fallback) |
| terminology | qwen2.5-32b-awq | full | no | 1.00 | +0.000 | 0 (fallback) |

## On the test patients

| Policy | F1 | F1 lost vs reference (95% CI) | Share sent | Cloud tokens | Safety sentences left out |
|---|---:|---|---:|---:|---:|
| menu | 0.547 | +0.000 (+0.000 to +0.000) | 1.00 | 416 | 0.00 |
| reference, whole note | 0.547 | +0.000 (+0.000 to +0.000) | 1.00 | 416 | 0.00 |
| reference, fixed cut 0.5 | 0.513 | +0.034 (+0.024 to +0.044) | 0.27 | 108 | 0.17 |
| local only (llama3.2-3b), whole note | 0.541 | +0.006 (−0.005 to +0.017) | 0.00 | 0 | 0.00 |

| Menu minus | Share sent (95% CI) |
|---|---|
| reference, whole note | +0.000 (+0.000 to +0.000) |
| reference, fixed cut 0.5 | +0.731 (+0.721 to +0.741) |
| local only (llama3.2-3b), whole note | +1.000 (+1.000 to +1.000) |

## Pre-registered verdicts

- quality non inferior to reference: **True**
- sends less than reference whole note: **False**
- sends less than reference fixed cut: **False**
- record types with a smaller or local model: **[]**

## By question type (test)

| Question type | Policy | F1 | F1 lost | Share sent |
|---|---|---:|---:|---:|
| patient_fact | menu | 0.586 | +0.000 | 1.00 |
| patient_fact | reference, whole note | 0.586 | +0.000 | 1.00 |
| patient_fact | reference, fixed cut 0.5 | 0.554 | +0.032 | 0.32 |
| patient_fact | local only (llama3.2-3b), whole note | 0.577 | +0.009 | 0.00 |
| timeline | menu | 0.609 | +0.000 | 1.00 |
| timeline | reference, whole note | 0.609 | +0.000 | 1.00 |
| timeline | reference, fixed cut 0.5 | 0.579 | +0.030 | 0.25 |
| timeline | local only (llama3.2-3b), whole note | 0.587 | +0.022 | 0.00 |
| relation | menu | 0.534 | +0.000 | 1.00 |
| relation | reference, whole note | 0.534 | +0.000 | 1.00 |
| relation | reference, fixed cut 0.5 | 0.515 | +0.019 | 0.29 |
| relation | local only (llama3.2-3b), whole note | 0.529 | +0.005 | 0.00 |
| terminology | menu | 0.459 | +0.000 | 1.00 |
| terminology | reference, whole note | 0.459 | +0.000 | 1.00 |
| terminology | reference, fixed cut 0.5 | 0.405 | +0.055 | 0.22 |
| terminology | local only (llama3.2-3b), whole note | 0.472 | −0.013 | 0.00 |

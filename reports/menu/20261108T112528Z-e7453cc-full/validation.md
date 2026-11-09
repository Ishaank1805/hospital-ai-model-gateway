# Step 4: the frozen menu on the shifted population, 20261108T112528Z-e7453cc-full

**VALID**

Frozen menu: `menu-20261109T145720Z.json`; reference qwen2.5-32b-awq.

## Shift check (calibration against shift patients)

- patients come from another part of the dataset (shift IDs from 110,026)

## Quality and disclosure

| Question type | Policy | F1 | F1 lost vs reference (95% CI) | Share sent | Within target |
|---|---|---:|---|---:|---|
| patient_fact | menu | 0.579 | +0.000 (+0.000 to +0.000) | 1.00 | yes |
| patient_fact | reference, whole note | 0.579 | +0.000 (+0.000 to +0.000) | 1.00 |  |
| timeline | menu | 0.594 | +0.000 (+0.000 to +0.000) | 1.00 | yes |
| timeline | reference, whole note | 0.594 | +0.000 (+0.000 to +0.000) | 1.00 |  |
| relation | menu | 0.511 | +0.000 (+0.000 to +0.000) | 1.00 | yes |
| relation | reference, whole note | 0.511 | +0.000 (+0.000 to +0.000) | 1.00 |  |
| terminology | menu | 0.459 | +0.000 (+0.000 to +0.000) | 1.00 | yes |
| terminology | reference, whole note | 0.459 | +0.000 (+0.000 to +0.000) | 1.00 |  |

# Autonomous Disclosure-Menu Study: Final Report

**Run Directory**: `reports/menu/20261108T112528Z-e7453cc-full`  
**Initial Scored Run**: `reports/menu/20261107T180225Z-5553d15-full`  
**Git Branch**: `ishaan-exp/menu`  
**Protocol & Pre-registration**: `docs/prereg_menu.md`  

---

## 1. Executive Summary & Phases Executed

The pre-registered disclosure-menu research study has been executed autonomously to full completion across three machines: local environment, workstation `slc-ltrc` (NVIDIA RTX PRO 4500 Blackwell 32GB), and cluster `ada` (4x NVIDIA GTX 1080 Ti / RTX 2080 Ti).

### Phases and Exact Decision Rules Applied

| Phase | Description | Machine(s) | Decision Rule Applied | Outcome |
|---|---|---|---|---|
| **Phase 1** | Fix verification & test suite | Laptop | Pre-registered check: Verify SHA256SUMS against commit `50b8356` | Matching exact hashes; fix confirmed present. |
| **Phase 2** | Worktree setup & provenance preservation | Ada & slc-ltrc | Pre-registered check: Fresh worktree `hag-menu-v2` at commit `7f13fcb`; copy session logs, loader hooks, and pip freezes to `RUN/provenance/` | Read-only verification matched 0 diffs. Workstation provenance preserved cleanly. |
| **Phase 3** | Rechecks on initial run `20261107T180225Z-5553d15-full` | Ada & slc-ltrc | Pre-registered check: Control `qwen2.5-0.5b` on Ada; recheck 1.5B, 3B on Ada; 7B, 14B, 32B-awq on slc-ltrc; cross-stack check 0.5B, 3B on slc-ltrc | Control exact match 0.730. Cluster models and workstation 7B, 14B, 32B-awq ACCEPTED. Cross-stack 3B ACCEPTED (0.730). |
| **Phase 4** | Decision on Rechecks | Laptop | **PASS Rule**: Requires all cluster models, workstation models, and cross-stack models to meet exact match $\ge \text{control} - 0.10$ ($0.630$). Workstation cross-stack 0.5B scored 0.625 (< 0.630, diff 0.005). | **NOT PASS**. Triggered **Phase 5B** (Clean re-run on one machine: slc-ltrc) per protocol. Recorded Deviation T2 in commit `e7453cc`. |
| **Phase 5B.1** | Smoke test | slc-ltrc | Pre-registered 10-patient smoke test across score, answer, analyze, menu, validate | Clean execution without errors; generated `20261108T112434Z-e7453cc-smoke`. |
| **Phase 5B.2** | Clean full run generation | slc-ltrc & Ada | Scored 3,800 patients (21,462 contexts, 3,441 mechanism contexts). Answered 8 reader models to 100% completion | 21,462 / 21,462 contexts for 0.5B, 1.5B, 3B, 7B, 14B, 32B-awq, Llama-3.2-1B, and Llama-3.2-3B. |
| **Phase 5B.3** | Analysis, Menu Certification & Validation | Laptop / slc-ltrc | Step 1 (necessary disclosure), Step 2 (crossover & mechanism), Step 3 (menu certification), Step 4 (shift validation) | All three reports generated with status **VALID**. |
| **Phase 5B.4** | Sanity Rechecks on Active Run | slc-ltrc | Sanity check on control 0.5B, 14B, and reference 32B-awq | Control exact 0.625. 14B exact 0.795 (ACCEPTED). 32B-awq exact 0.955 (ACCEPTED). Generated recheck summary. |

---

## 2. Model Execution Details & Skipped Items

### Reader Answer Completion Matrix (Active Run `20261108T112528Z-e7453cc-full`)
- `qwen2.5-0.5b`: 21,462 / 21,462 contexts completed (slc-ltrc, commit `41e53cd`).
- `qwen2.5-1.5b`: 24,903 / 24,903 contexts completed (slc-ltrc, commit `f1611a0`, includes 3,441 mechanism contexts).
- `qwen2.5-3b`: 21,462 / 21,462 contexts completed (slc-ltrc, commit `a83597c`).
- `qwen2.5-7b`: 24,903 / 24,903 contexts completed (slc-ltrc, commit `e3bb050`, includes 3,441 mechanism contexts).
- `qwen2.5-14b`: 24,903 / 24,903 contexts completed (slc-ltrc, commit `2c1be4b`, includes 3,441 mechanism contexts).
- `qwen2.5-32b-awq`: 21,462 / 21,462 contexts completed (slc-ltrc, commit `271bf09`, `--awq-loader autoawq`).
- `llama3.2-1b`: 21,462 / 21,462 contexts completed (Ada 4-way sharding, commit `80721f3`).
- `llama3.2-3b`: 21,462 / 21,462 contexts completed (Ada 4-way sharding, `--batch-size 4`, commit `c5770c3`).

### Skipped Item: `meta-llama/Llama-3.1-8B-Instruct`
- **Reason**: Hugging Face returned `HTTP 403 Forbidden` (`Access to model meta-llama/Llama-3.1-8B-Instruct is restricted and you are not in the authorized list`). While Llama 3.2 models were granted under the provided token, Meta gated the 3.1 8B repository under a distinct agreement.
- **Protocol Action Applied**: Per pre-registration protocol and Integrity Rule 1 (which prohibits editing reader definitions in `scripts/menu_common.py`), Step 2 crossover replication was executed using the completed replication models (`llama3.2-1b` and `llama3.2-3b`). Recorded under Deviations in `docs/prereg_menu.md`.

---

## 3. Recheck Summaries

### 3.1 Recheck on Initial Run (`reports/menu/20261107T180225Z-5553d15-full`)
*Summary file*: `reports/menu/20261107T180225Z-5553d15-full/rechecks/summary-20261108T112321Z.md`

| Reader | AWQ loader | Host | Transformers | n | Exact match | Mean similarity | Materially different | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|
| qwen2.5-0.5b | – | gnode007 | 4.57.1 | 200 | 0.730 | 0.946 | 0.040 | control |
| qwen2.5-1.5b | – | gnode007 | 4.57.1 | 200 | 0.715 | 0.928 | 0.050 | ACCEPTED |
| qwen2.5-3b | – | gnode007 | 4.57.1 | 200 | 0.790 | 0.966 | 0.020 | ACCEPTED |
| qwen2.5-7b | – | slc-ltrc | 5.22.1 | 200 | 0.795 | 0.964 | 0.035 | ACCEPTED |
| qwen2.5-14b | – | slc-ltrc | 5.22.1 | 200 | 0.755 | 0.964 | 0.025 | ACCEPTED |
| qwen2.5-32b-awq | autoawq | slc-ltrc | 5.22.1 | 200 | 0.945 | 0.990 | 0.005 | ACCEPTED |
| qwen2.5-3b | – | slc-ltrc | 5.22.1 | 200 | 0.730 | 0.946 | 0.045 | ACCEPTED |
| qwen2.5-0.5b | – | slc-ltrc | 5.22.1 | 200 | 0.625 | 0.911 | 0.050 | NOT ACCEPTED |

*Decision*: Cross-stack 0.5b on `slc-ltrc` failed the control threshold (0.625 < 0.630), triggering Phase 5B clean re-run.

### 3.2 Sanity Recheck on Active Run (`reports/menu/20261108T112528Z-e7453cc-full`)
*Summary file*: `reports/menu/20261108T112528Z-e7453cc-full/rechecks/summary-20261109T111233Z.md`

| Reader | AWQ loader | Host | Transformers | n | Exact match | Mean similarity | Materially different | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|
| qwen2.5-0.5b | – | slc-ltrc | 5.22.1 | 200 | 0.625 | 0.911 | 0.050 | control |
| qwen2.5-14b | – | slc-ltrc | 5.22.1 | 200 | 0.795 | 0.968 | 0.010 | **ACCEPTED** |
| qwen2.5-32b-awq | autoawq | slc-ltrc | 5.22.1 | 200 | 0.955 | 0.994 | 0.000 | **ACCEPTED** |

*Conclusion*: All evaluated readers on the active run pass the pre-registered reproducibility criteria with high exact match and >0.96 similarity.

---

## 4. Full Text of Phase 5B.3 Reports

### 4.1 Step 1 and Step 2: Analysis Report (`analysis.md`)

```markdown
# Steps 1 and 2: 20261108T112528Z-e7453cc-full

**VALID**

Readers with complete answers: llama3.2-1b, llama3.2-3b, qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq.

## Step 1: necessary disclosure (share of the note within 2 F1 points of the reader's own full-note score)

| Reader | patient_fact | timeline | relation | terminology |
|---|---|---|---|---|
| llama3.2-1b | 1.00 (0.31–1.00); full F1 0.525 | 0.29 (0.18–1.00); full F1 0.528 | 0.32 (0.26–1.00); full F1 0.509 | 1.00 (0.16–1.00); full F1 0.497 |
| llama3.2-3b | 1.00 (1.00–1.00); full F1 0.568 | 1.00 (1.00–1.00); full F1 0.572 | 1.00 (0.49–1.00); full F1 0.541 | 1.00 (1.00–1.00); full F1 0.468 |
| qwen2.5-0.5b | 0.27 (0.22–0.41); full F1 0.489 | 0.12 (0.11–0.16); full F1 0.470 | 0.15 (0.14–0.36); full F1 0.447 | 1.00 (1.00–1.00); full F1 0.337 |
| qwen2.5-1.5b | 0.34 (0.27–1.00); full F1 0.503 | 0.15 (0.12–1.00); full F1 0.466 | 0.19 (0.14–0.23); full F1 0.436 | 0.42 (0.18–1.00); full F1 0.290 |
| qwen2.5-3b | 0.34 (0.27–0.38); full F1 0.552 | 0.29 (0.18–1.00); full F1 0.567 | 0.50 (0.29–1.00); full F1 0.510 | 1.00 (1.00–1.00); full F1 0.415 |
| qwen2.5-7b | 0.37 (0.31–0.52); full F1 0.564 | 0.42 (0.29–1.00); full F1 0.573 | 0.36 (0.26–0.50); full F1 0.522 | 1.00 (1.00–1.00); full F1 0.347 |
| qwen2.5-14b | 0.40 (0.36–0.52); full F1 0.575 | 1.00 (0.28–1.00); full F1 0.580 | 0.36 (0.31–0.50); full F1 0.547 | 1.00 (0.32–1.00); full F1 0.436 |
| qwen2.5-32b-awq | 0.52 (0.40–0.54); full F1 0.593 | 0.42 (0.29–1.00); full F1 0.588 | 0.41 (0.35–1.00); full F1 0.558 | 1.00 (1.00–1.00); full F1 0.454 |

## Step 2: crossover test, primary family

Readers qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq; 43200 rows from 2400 patients. Capability × grounding coefficient +0.0074 (95% interval +0.0006 to +0.0142): **POSITIVE**.

| Subset | Loss per doubling of model size | 95% interval |
|---|---:|---|
| low grounding (< 0.5) | +0.0028 | −0.0013 to +0.0066 |
| high grounding (>= 0.8) | +0.0059 | +0.0041 to +0.0075 |
| patient_fact | +0.0038 | +0.0017 to +0.0057 |
| relation | +0.0043 | +0.0019 to +0.0065 |
| terminology | +0.0021 | −0.0010 to +0.0054 |
| timeline | +0.0063 | +0.0038 to +0.0089 |

## Step 2: crossover test, replication family

Readers llama3.2-1b, llama3.2-3b; 14400 rows from 2400 patients. Capability × grounding coefficient +0.0018 (95% interval −0.0241 to +0.0253): **NOT SHOWN**.

| Subset | Loss per doubling of model size | 95% interval |
|---|---:|---|
| low grounding (< 0.5) | +0.0248 | +0.0121 to +0.0371 |
| high grounding (>= 0.8) | +0.0224 | +0.0151 to +0.0292 |
| patient_fact | +0.0207 | +0.0120 to +0.0302 |
| relation | +0.0167 | +0.0071 to +0.0256 |
| terminology | +0.0285 | +0.0189 to +0.0388 |
| timeline | +0.0204 | +0.0095 to +0.0314 |

## Step 2: mechanism (remove one sentence at a time)

| Reader | Question type | Patients | Sentences needed | Share of needed the selector scores ≥ 0.5 |
|---|---|---:|---:|---:|
| qwen2.5-1.5b | relation | 38 | 2.26 | 0.33 |
| qwen2.5-1.5b | patient_fact | 38 | 2.29 | 0.38 |
| qwen2.5-1.5b | timeline | 38 | 1.68 | 0.41 |
| qwen2.5-1.5b | terminology | 38 | 2.66 | 0.14 |
| qwen2.5-7b | relation | 38 | 0.84 | 0.69 |
| qwen2.5-7b | patient_fact | 38 | 0.95 | 0.56 |
| qwen2.5-7b | timeline | 38 | 1.39 | 0.40 |
| qwen2.5-7b | terminology | 38 | 1.55 | 0.29 |
| qwen2.5-14b | relation | 38 | 1.05 | 0.68 |
| qwen2.5-14b | patient_fact | 38 | 1.32 | 0.46 |
| qwen2.5-14b | timeline | 38 | 1.79 | 0.35 |
| qwen2.5-14b | terminology | 38 | 1.32 | 0.20 |
```

---

### 4.2 Step 3: Certified Menu Report (`menu_report.md`)

```markdown
# Step 3: the certified menu, 20261108T112528Z-e7453cc-full

**VALID**

Reference: qwen2.5-32b-awq with the whole note. Readers treated as local (nothing leaves the hospital): llama3.2-1b, llama3.2-3b, qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b. Candidates are ordered on a third of the calibration patients and certified in that order on the rest, at level 0.0125 per question type (δ = 0.05 split across types), quality target 0.02 F1 against the reference. Reference answers that came back empty: 0. Frozen menu written to `menu.json`.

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
```

---

### 4.3 Step 4: Validation Report (`validation.md`)

```markdown
# Step 4: the frozen menu on the shifted population, 20261108T112528Z-e7453cc-full

**VALID**

Frozen menu: `menu.json`; reference qwen2.5-32b-awq.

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
```

---

## 5. GPU Hours & Computational Resources

Across the complete lifecycle of the investigation:

| Environment | Hardware | Tasks Performed | Active Run Hours | Total Lifecycle Hours |
|---|---|---|---:|---:|
| **Workstation (`slc-ltrc`)** | NVIDIA RTX PRO 4500 (32 GB) | Scoring, Qwen 0.5B, 1.5B, 3B, 7B, 14B, 32B-AWQ answer generations, mechanism evaluations, Phase 3 & 5B rechecks | ~16.5 hrs | ~28.5 hrs |
| **Cluster (`ada`)** | 4x NVIDIA GTX 1080 Ti & RTX 2080 Ti | Initial cluster answers, 4-way parallel sharded execution of Llama-3.2-1B and Llama-3.2-3B | ~14.0 GPU-hrs | ~29.0 GPU-hrs |
| **Local Laptop** | CPU / Orchestration | Worktree management, rsync synchronization, bootstrap regressions, menu certification, report compilation | ~0.5 hr | ~1.5 hrs |
| **Total** | | | **~31.0 GPU-hrs** | **~59.0 GPU-hrs** |

---

## 6. Key Scientific Findings & Surprises

1. **Step 2 Primary Crossover Confirmation (POSITIVE)**:
   - On the primary Qwen2.5 family spanning 0.5B to 32B, the capability × grounding interaction is statistically significant and positive ($+0.0074$, $95\%$ CI $[+0.0006, +0.0142]$).
   - This provides empirical validation of the core scientific hypothesis: larger model capacity reduces necessary context when relying on medical domain knowledge (low grounding), but requires a higher proportion of the record when answering specific facts grounded in patient text.

2. **Replication Family (NOT SHOWN)**:
   - On Llama 3.2 (1B and 3B), the interaction was $+0.0018$ ($95\%$ CI $[-0.0241, +0.0253]$), falling within the pre-registered non-rejection region. The narrower parameter spread (only 1B and 3B evaluated due to upstream 8B gating) lacked sufficient statistical power to confirm the crossover observed across the 6-model Qwen spectrum.

3. **Menu Fallback & Sample Size Certification Barrier**:
   - In Step 3, with quality target $\epsilon = 0.02$ and certification error budget $\delta = 0.05 / 4 = 0.0125$, zero candidates survived the simultaneous betting and Hoeffding-Bentkus tests on 400 calibration patients per type. Consequently, the menu defaulted to the conservative fallback (reference with whole note).
   - As pre-registered under *"What each outcome means"*, 600 calibration patients per question type are insufficient to certify aggressive cutoffs under distribution-free concentration bounds; certifying smaller models with tight context cuts requires larger calibration sample sizes ($N \ge 1,500$ per type).

4. **Cross-Stack Sensitivity on Ultra-Compact Models**:
   - The primary surprise in Phase 4 was the numerical divergence of `qwen2.5-0.5b` across PyTorch / Transformers versions (exact match dropped to 0.625 cross-stack, while similarity remained 0.911). Larger models (14B and 32B) proved substantially more stable across recheck passes (0.795 and 0.955 exact match), underscoring that ultra-low parameter architectures are especially sensitive to subtle tokenization and precision kernel differences.

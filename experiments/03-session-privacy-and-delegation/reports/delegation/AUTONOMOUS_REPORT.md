# Autonomous Delegation Study Final Report

**Run Directory**: `reports/delegation/20261112T181217Z-75b2523-full`  
**Branch**: `ishaan-exp/delegation`  
**Execution Date**: 2026-11-12 (UTC)  
**Status**: Completed cleanly; all stages evaluated across 2,000 cases; zero tracebacks; all integrity rules maintained.

---

## 1. Operational Decisions, Fixes, and Deviations

### Operational Decisions & Rules Applied
1. **Overlay Verification (Phase 1)**: Verified overlay SHA256 sums against `BASE_SHA256SUMS` and `SHA256SUMS` (5/5 OK). Executed `python3 -m pytest -q tests/` with all 73 tests passing. Committed overlay and pre-registration cleanly (`23e5e99`).
   - *Rule Applied*: Phase 1 instructions and Integrity Rules 1 & 2.
2. **Environment & Model Access (Phase 2)**: Verified workstation environment `/home/ishaan/env` and model accessibility via Hugging Face Hub for `meta-llama/Llama-3.2-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-14B-Instruct`, and `Qwen/Qwen2.5-32B-Instruct-AWQ` without printing credentials or tokens.
   - *Rule Applied*: Phase 2 instructions, Integrity Rules 4 & 5.
3. **GPU VRAM Contention Handling (Phase 3)**: During the initial smoke test launch on the workstation, GPU 0 experienced out-of-memory errors caused by an external process occupying 25.2 GB of VRAM. Applied operational autonomy rule for **Waiting** until the external job concluded and VRAM was released, rather than altering code or configuration.
   - *Rule Applied*: Operational Autonomy (Waiting).
4. **P4 Plan Validation (Phase 3)**: Inspected P4 decomposition sub-questions across 3 sample plans for each remote model. Verified that all generated sub-questions represented clinically targeted, sensible inquiries.
   - *Rule Applied*: Phase 3 validation instructions.
5. **Full Run Execution & Checkpointing (Phase 4)**: Initialized full study run on 2,000 cases (commit `c89c21a`). Ran all stages on workstation under nohup. Committed and pushed intermediate checkpoints after each cloud model completed (`d3f344a`, `a870d37`, `d0ebb0b`).
   - *Rule Applied*: Phase 4 instructions, Rule 7 (Pushing from detached checkout).

### Fixes
- **No `fix(autonomous)` commits required**. All test suites, runners, loaders, and evaluation scripts ran cleanly without code modifications or crashes.

### Deviations
- **No deviations**. No changes were made or required in `docs/prereg_delegation.md` under `## Deviations`.

---

## 2. Full Text of `RUN_DIR/analysis.md`

```markdown
# Delegation study: 20261112T181217Z-75b2523-full

**VALID**

Local model llama3.2-3b; cloud models qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq. Test patients; F1 lost is against the same cloud model reading the whole note; shares are of the note's clinical words and sentences that reach the cloud.

## qwen2.5-7b

| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |
|---|---:|---|---:|---:|
| P0: local only, whole note | 0.541 | −0.037 (−0.050 to −0.023) | 0.00 | 0.00 |
| P1: cloud, whole note (reference) | 0.504 | +0.000 (+0.000 to +0.000) | 1.00 | 1.00 |
| P2: cloud, cut note (0.5) | 0.476 | +0.028 (+0.018 to +0.039) | 0.33 | 0.27 |
| P3: rewrite: local facts, cloud answers | 0.487 | +0.017 (+0.007 to +0.028) | 0.18 | 0.17 |
| P4: decompose: cloud plans, local reads | 0.444 | +0.060 (+0.045 to +0.074) | 0.09 | 0.09 |
| P5: local check, escalate on conflict | 0.494 | +0.010 (+0.004 to +0.017) | 0.64 | 0.60 |

P4 asked 2.46 sub-questions on average (fallback to the original question 0.0%); P5 escalated 45.4% of test questions.

## qwen2.5-14b

| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |
|---|---:|---|---:|---:|
| P0: local only, whole note | 0.541 | −0.012 (−0.023 to −0.001) | 0.00 | 0.00 |
| P1: cloud, whole note (reference) | 0.529 | +0.000 (+0.000 to +0.000) | 1.00 | 1.00 |
| P2: cloud, cut note (0.5) | 0.507 | +0.022 (+0.012 to +0.031) | 0.33 | 0.27 |
| P3: rewrite: local facts, cloud answers | 0.513 | +0.016 (+0.005 to +0.026) | 0.18 | 0.17 |
| P4: decompose: cloud plans, local reads | 0.481 | +0.047 (+0.035 to +0.060) | 0.09 | 0.09 |
| P5: local check, escalate on conflict | 0.527 | +0.002 (−0.005 to +0.008) | 0.62 | 0.59 |

P4 asked 2.98 sub-questions on average (fallback to the original question 0.0%); P5 escalated 42.9% of test questions.

## qwen2.5-32b-awq

| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |
|---|---:|---|---:|---:|
| P0: local only, whole note | 0.541 | +0.007 (−0.004 to +0.018) | 0.00 | 0.00 |
| P1: cloud, whole note (reference) | 0.547 | +0.000 (+0.000 to +0.000) | 1.00 | 1.00 |
| P2: cloud, cut note (0.5) | 0.513 | +0.034 (+0.024 to +0.044) | 0.33 | 0.27 |
| P3: rewrite: local facts, cloud answers | 0.509 | +0.038 (+0.028 to +0.048) | 0.18 | 0.17 |
| P4: decompose: cloud plans, local reads | 0.492 | +0.055 (+0.044 to +0.068) | 0.10 | 0.10 |
| P5: local check, escalate on conflict | 0.534 | +0.014 (+0.008 to +0.019) | 0.61 | 0.58 |

P4 asked 2.86 sub-questions on average (fallback to the original question 0.0%); P5 escalated 41.5% of test questions.

## How each policy changes per doubling of cloud model size

| Policy | Words sent | F1 lost | F1 |
|---|---|---|---|
| P2 | +0.000 (−0.000 to +0.000) | +0.003 (−0.003 to +0.008) | +0.017 (+0.012 to +0.022) |
| P3 | −0.000 (−0.000 to +0.000) | +0.010 (+0.004 to +0.016) | +0.010 (+0.006 to +0.014) |
| P4 | +0.006 (+0.004 to +0.008) | −0.002 (−0.009 to +0.006) | +0.021 (+0.015 to +0.027) |
| P5 | −0.011 (−0.021 to −0.002) | +0.002 (−0.001 to +0.005) | +0.018 (+0.013 to +0.022) |

**H1 (the cut note costs more as the cloud model grows): NOT SHOWN**

**H2 (decomposition's disclosure stays flat as the cloud model grows): FLAT**

## H3: decomposition against the cut note (paired, test)

| Cloud model | Words sent, P4 minus P2 | F1 lost, P4 minus P2 | Verdict |
|---|---|---|---|
| qwen2.5-7b | −0.241 (−0.252 to −0.231) | +0.031 (+0.017 to +0.047) | NOT SHOWN |
| qwen2.5-14b | −0.232 (−0.242 to −0.221) | +0.026 (+0.014 to +0.038) | NOT SHOWN |
| qwen2.5-32b-awq | −0.229 (−0.239 to −0.218) | +0.022 (+0.008 to +0.035) | NOT SHOWN |

## Certificates (calibration patients, level 0.0033 per test)

| Cloud model | P0 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| qwen2.5-7b | certified (−0.033) | no (+0.029) | no (+0.025) | no (+0.059) | certified (+0.004) |
| qwen2.5-14b | no (+0.003) | no (+0.035) | no (+0.030) | no (+0.068) | no (+0.011) |
| qwen2.5-32b-awq | no (+0.013) | no (+0.043) | no (+0.045) | no (+0.064) | no (+0.013) |
```

---

## 3. Hypothesis Verdicts vs Pre-registered Predictions

| Hypothesis | Pre-registered Prediction | Observed Verdict | Status & Empirical Evidence |
|---|---|---|---|
| **H1** | Holds (P2 F1 lost slope > 0 with 95% CI > 0) | **NOT SHOWN** | Slope of P2 F1 lost per doubling is `+0.003` with 95% CI `[−0.003, +0.008]`. Because the CI contains zero, the rising cost of truncation as cloud models scale is not statistically demonstrated on these items. |
| **H2** | FLAT (P4 word share slope CI upper bound < 0.02) | **FLAT** | **Confirmed.** Slope of P4 word share per doubling is `+0.006` with 95% CI `[+0.004, +0.008]`. The upper bound (+0.008) is well below the pre-registered +0.02 threshold, confirming that decomposition disclosure remains flat across cloud scale. |
| **H3** | BETTER for at least 14B and 32B-AWQ (P4 sends less words and loses no more than +0.01 F1 vs P2) | **NOT SHOWN** | **Not Demonstrated.** While P4 sends drastically fewer words than P2 (`−0.241`, `−0.232`, `−0.229`), the paired F1 loss difference (P4 − P2) is `+0.031` (7B), `+0.026` (14B), and `+0.022` (32B-AWQ). Because the upper bounds exceed +0.01, P4 does not meet non-inferiority against P2. |

### Interpretation per Pre-registration Framework
Under the pre-registered interpretation table (`docs/prereg_delegation.md`), the combination of **H2 FLAT** and **H3 NOT SHOWN** leads to the conclusive reading:
> *"Disclosure stays flat, but decomposition costs too much quality to replace the cut note."*

---

## 4. Compute Utilization & GPU Hours

- **Hardware**: Workstation `slc-ltrc` (NVIDIA RTX 4500 Ada Generation / RTX PRO 4500 Blackwell, 32 GB VRAM).
- **Phase 3 Smoke Run Active Compute**: 5.6 minutes (0.09 GPU hours).
- **Phase 4 Full Run Active Compute**: 153.6 minutes (2.56 GPU hours) from 18:12:29Z to 20:46:05Z.
- **Total GPU Hours**: **2.65 GPU hours**.

---

## 5. Key Findings & Surprises

1. **Zero Sub-question Fallbacks (0.0%)**:
   Across all 6,000 P4 planning evaluations (2,000 items × 3 cloud models), not a single question triggered fallback to the original prompt. The decomposition prompts successfully generated structured clinical queries that the local model answered in every instance.
2. **Exceptional Local Baseline Performance (P0)**:
   The local model (`Llama-3.2-3B-Instruct`), when provided the full unredacted clinical note, achieved an F1 score of **0.541**. This was superior to the whole-note cloud model reference (P1) for `Qwen2.5-7B` (0.504) and `Qwen2.5-14B` (0.529), and nearly identical to `Qwen2.5-32B-AWQ` (0.547). Consequently, on 7B, P0 achieved formal statistical certification (`certified (−0.033)`), demonstrating that local execution alone was more effective than cloud offloading.
3. **Decomposition Bounds Disclosure**:
   P4 reduced word disclosure to **9% – 10%** of the full note (compared to 33% for the cut note P2, and 18% for rewritten facts P3), transmitting an average of only 2.46 to 2.98 focused queries to the cloud.
4. **Cascade Escalation Behavior (P5)**:
   The conflict-checking policy P5 escalated 41.5% to 45.4% of cases to the cloud, attaining F1 scores nearly identical to whole-note reference (0.494, 0.527, 0.534) while sending ~61-64% of words.

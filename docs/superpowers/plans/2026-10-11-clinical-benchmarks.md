# Clinical Privacy and Minimization Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement task-by-task. The user delegates all decisions and waives review gates.

**Goal:** Implement and honestly benchmark alternative local privacy and task minimization methods for clinical LLM routing.

**Architecture:** Common character-span contracts wrap pinned baseline algorithms, Presidio, pyDeid, and Laya. Reproducible commands emit per-patient metrics and manifests; unavailable weights never trigger an unfitted fallback.

**Tech Stack:** Python 3.12, pytest, Presidio/spaCy, pyDeid, Laya/PyTorch, Transformers.

**Spec:** `docs/superpowers/specs/2026-10-11-clinical-benchmarks-design.md`

## Global Constraints

- Work in the existing `anivarth` checkout; never push, merge, or modify another branch.
- No hosted inference or spending is necessary.
- Threshold tuning uses validation only, with test settings frozen.
- Record actual runs; no fabricated performance claims.

## Review Focus

- Empty gold spans must penalize false positives: Task 1 metrics tests.
- Clinical numbers and negation must survive segmentation: Task 3 tests.
- Missing trained weights must fail rather than create a random baseline: Task 3 tests.
- Silver privacy annotations cannot imply exhaustive precision: Task 2 report tests.
- SDK truncation or missing answers must not silently lose evidence: Task 3 adapter tests.

### Task 1: Shared contracts and reproducible baseline assets

Files: `clinical_gateway/contracts.py`, `clinical_gateway/metrics.py`, `scripts/export_baselines.py`, `tests/test_metrics.py`, `pyproject.toml`.
Interfaces: `Span(start, end, label)`; `span_metrics(predicted, gold, text_length) -> dict`; baseline export produces hashed manifest and pinned assets.
- [ ] Write tests for disjoint, duplicate, empty-gold, and invalid spans; run pytest and observe failure.
- [ ] Implement contracts and metrics; run pytest to pass.
- [ ] Export baseline privacy/selector source, evaluation data, archival reports, and tokenizer metadata from the pinned commit; verify hashes and patient splits.
- [ ] Commit this tested foundation locally.

### Task 2: Privacy adapters and benchmark

Files: `clinical_gateway/privacy.py`, `clinical_gateway/benchmark_privacy.py`, `tests/test_privacy.py`, `data/privacy_fixtures.jsonl`.
Interfaces: `redact(text, profile=None) -> PrivacyResult`; benchmark CLI accepts dataset, methods, output, and limit.
- [ ] Test exact synthetic PHI removal without losing doses, repeated identifiers, source spans, and silver report labeling; observe failing tests.
- [ ] Implement original baseline adapter, stock Presidio, clinical Presidio, pyDeid, exact fixtures, and reproducible benchmark output.
- [ ] Install pinned dependencies in the local environment; run integration tests and matched privacy benchmarks.
- [ ] Commit code, tests, and actual reports locally.

### Task 3: Laya selection and baseline comparison

Files: `clinical_gateway/selection.py`, `clinical_gateway/benchmark_selection.py`, `tests/test_selection.py`.
Interfaces: `select(note, question, task, token_budget) -> SelectionResult`; common tokenizer measures all retained contexts.
- [ ] Test complete source sentences, decimals/titles/negation, strict budgets, nonfinite scores, missing answers, and checkpoint refusal; observe failures.
- [ ] Implement Laya typed sentence scoring, full/lexical references, and pinned PubMedBERT adapter without unfitted fallback.
- [ ] Run real Laya inference on a representative held-out sample, then the full test split when host resources permit. Compare archival PubMedBERT predictions with clear historical labeling if original weights cannot be found.
- [ ] Commit verified implementation and actual reports locally.

### Task 4: Combined pipeline and downstream reproducibility

Files: `clinical_gateway/pipeline.py`, `clinical_gateway/benchmark_qa.py`, `tests/test_pipeline.py`, `README.md`, `reports/comparison.md`.
Interfaces: combined pipeline sanitizes note and question locally before selection; local QA command consumes fixed settings and emits utility/token/latency metrics.
- [ ] Write tests for question PHI, empty selection abstention, and preprocessing cost accounting; observe failure.
- [ ] Implement pipeline and reproducible local downstream QA harness.
- [ ] Run complete suite, inspect reports, document measured results and resource limitations, and request an independent final review.
- [ ] Keep all commits local on `anivarth`; do not merge or push.

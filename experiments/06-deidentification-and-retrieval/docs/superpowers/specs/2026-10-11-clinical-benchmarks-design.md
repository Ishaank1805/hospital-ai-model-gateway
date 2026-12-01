# Clinical privacy and evidence selection design

Build local, interchangeable privacy and evidence selection components for the hospital LLM router. Evaluate information leakage, clinical evidence preservation, and processing overhead before recommending routing changes. The user delegates design decisions and explicitly waives review pauses. Work in the existing `anivarth` checkout; never push, merge, or modify another branch.

## Architecture

Use a new Python package, `clinical_gateway`, rather than importing the whole experimental gateway into the empty branch. Preserve reference code and data from pinned `origin/ishaan` commit `ebcef30759c37311b1e5769d9f2b7db5ae749a19` under `baselines/` and `data/`. Record source hashes. Keep upstream algorithms intact; adapters provide a common interface. Do not silently replace trained models with random classification heads.

Privacy adapters return detected original character spans, entity labels, and redacted text. Compare the original profile-assisted redactor with profile-free Presidio, Presidio plus clinical MRN patterns, and pyDeid (a clinically focused research implementation). Report profile-assisted and profile-free conditions separately. Redact questions as well as notes in the combined pipeline.

Selection adapters return original sentence spans, scores, retained text, empty status, and budget violations. Laya (`Dancing-coin/l-aya`, `convaiinnovations/laya`) scores whether each sentence provides evidence for the task/question using its typed boolean `noul` decision. Preserve source wording and order; do not generate replacement clinical facts. Use bounded neighboring context and explicitly reject SDK truncation rather than silently dropping evidence. Compare against the pinned PubMedBERT overlapping-window selector, full notes, and a lexical sanity baseline. Threshold tuning uses validation only, with test settings frozen.

## Evaluation

Privacy: use existing injected notes for profile-matched identifier leakage, clearly labeled silver annotations; add deterministic synthetic clinical fixtures with exact spans and clinical lookalikes. Profile dictionaries are not supplied to profile-free detectors. Report character and exact-entity metrics, per-type recalls, residual known identifier rate, false redactions, warm processing latency, cold initialization separately, and dataset hashes. Unknown identifiers outside silver annotations cannot support precision claims.

Selection: reuse the 300-patient selector test split and its heuristic gold spans. Compare character overlap, per-task scores, empty rate, common-tokenizer input reduction, budget overruns, and latency. Report existing PubMedBERT predictions as historical paired evidence only if weights are unavailable; distinguish archival comparisons from fresh inference. Do not retrain or substitute an unfitted head and call it the original baseline.

Downstream QA: use identical fixed model, prompt, generation parameters, and patients across methods. Include transformation overhead and output tokens in cost accounting. No hosted inference or spending is necessary; support local inference and report unavailable executions honestly on this CPU-only host. Evidence-overlap results alone cannot establish clinical safety or downstream quality.

## Operational behavior and tests

Fail explicitly on missing dependencies, missing trained weights, malformed annotations, nonfinite scores, invalid offsets, or incomplete model responses. Empty input succeeds without inference. Enforce positive token budgets; never cut a sentence or quietly bypass privacy on empty selection. Tests cover overlap deduplication, gold-free false positives, profile advantage, clinical decimals/negation, source-order selection, unsupported model output, and benchmark provenance. Record actual runs; no fabricated performance claims.

## Sources

- Presidio: https://presidio.dataprivacystack.org/
- Laya: https://github.com/Dancing-coin/l-aya
- pyDeid implementation: https://github.com/GEMINI-Medicine/pyDeid
- pyDeid paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11752853/


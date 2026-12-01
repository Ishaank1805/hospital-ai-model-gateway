# Clinical LLM Router: Alternative Privacy and Task Minimization

## Objective

Build toward a hospital gateway that routes clinical tasks between LLMs while protecting patient privacy, preserving clinical utility, and reducing inference cost. This branch will explore alternative privacy and task-based minimization implementations and benchmark them against the existing work.

## Scope and branch rules

- Work on the new `anivarth` branch.
- Do not push anything to any branch or another repository.
- Implementation authorized on 2026-10-11. The user delegates design decisions and waives review pauses. Use Superpowers planning, test-driven implementation, and verification.
- Use `origin/improve-selector-inference` and `origin/ishaan` as reference implementations. The latter contains the latest overlapping-window PubMedBERT selector and benchmark results available locally.

## Privacy implementation and comparison

1. Verify the intended Microsoft open-source privacy tool. Microsoft Presidio appears to be the intended project.
2. Implement the selected tool for detecting and redacting or anonymizing sensitive identifiers in clinical notes.
3. Benchmark it against the existing branch's privacy pipeline, including its entity redaction and privacy auditing, under equivalent conditions.
4. Research a small number of strong alternatives from research papers or established open-source implementations. Include only methods with a credible chance of outperforming the baseline for clinical text; avoid a broad, unfocused comparison.
5. Measure identifier detection precision and recall, residual identifier leakage in transformed notes and model outputs, clinical information preservation, latency, and processing cost. Record results by identifier type and separate direct identifiers from clinically relevant information.

## Task-based minimization implementation and comparison

1. Use Laya (`https://github.com/Dancing-coin/l-aya`, checkpoint `convaiinnovations/laya`), the open-source typed-decision model matching the requested Jev-like description. Score sentence relevance and preserve original clinical text.
2. Evaluate whether it can select or produce the minimum clinical context needed for a given question and task.
3. Benchmark it against the task-conditioned PubMedBERT implementation, using the latest overlapping-window inference in `origin/ishaan` as the primary baseline.
4. Compare evidence precision, recall, and F1; context and token reduction; downstream answer quality and clinical entity recall; empty selections; latency; and total processing cost, including minimization overhead.
5. Include full-note input as a reference and report results by clinical task, especially question answering, relation extraction, and temporal information extraction.

## Benchmark design

- Inspect and pin the reference branch commits before implementation so comparisons are reproducible.
- Reuse compatible datasets, patient splits, tasks, downstream models, prompts, and evaluation settings from the existing experiments.
- Keep test patients separate from training and tuning data; use synthetic identifiers for controlled privacy evaluation.
- Rerun comparable baselines where practical rather than treating previously committed metrics as directly comparable to new runs.
- Evaluate privacy and minimization individually, then assess their combined effect on downstream clinical utility and cost.
- Document configurations, dataset provenance, limitations, and failure cases. Report measured monetary cost where available and clearly label token-count proxies.

## Later deliverables

- Alternative privacy and minimization implementations on `anivarth`.
- Reproducible benchmark scripts and configurations.
- Comparison tables and a brief recommendation on which components should feed the clinical LLM router.
- Findings on how privacy constraints and task-specific context reduction should inform subsequent model-routing decisions.

## Execution

- Design: `docs/superpowers/specs/2026-10-11-clinical-benchmarks-design.md`.
- Implementation tasks: `docs/superpowers/plans/2026-10-11-clinical-benchmarks.md`.
- Pin the existing baseline at `ebcef30759c37311b1e5769d9f2b7db5ae749a19`.
- Privacy candidates: original profile-assisted redactor, stock Presidio, clinically extended Presidio, and research-backed pyDeid.
- Report archival PubMedBERT comparisons separately if the original trained weights are unavailable; do not substitute a random classifier.
- Workstation constraints: no simultaneous CPU model runs or other background workloads during them. Use one CPU thread, in-process temperature checks, pauses at 75 C until 65 C, and regular cooling rests. Do not install a large AMD GPU stack or download additional models; disk space is limited.

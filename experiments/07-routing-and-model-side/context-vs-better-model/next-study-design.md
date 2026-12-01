# Clinical evidence checks for action selection

The confidence, lexical support, and polynomial feature studies have not
established a reproducible accuracy gain. Preserve all of those results.

The next candidate method should estimate whether a missing fact would
resolve a particular ambiguity. For each base answer, form a contrast between
it and the strongest alternative using the base reader's option scores.
Retrieve passages that mention the contrast entities and retain source dates,
negation, and medication start/stop status. Fit intervention gains from actual
answers on the resulting passages. The comparison must include ordinary
question-based retrieval, answer-conditioned lexical retrieval, and a
confidence cascade with the same extra small-reader computation.

The proposed scope is question answering from published fictional charts.
Medication status and temporal contradictions are candidate strata. Assign
them using question wording and chart evidence before examining action
outcomes. Avoid interpreting an irrelevant or truncated passage as medically
decisive without a source-level check.

Closest overlap includes Differential Evidence for Medical Reasoning
(arXiv 2611.13233), which extracts option-specific evidence for MCQs;
MedDEx (2610.15912), which separates patient-state extraction from deterministic
guideline execution; and the longitudinal context comparison (2610.00562).
Those works rule out claiming option contrasts, structured state, or
temporal retrieval alone as the contribution. A contribution would require
a demonstrated intervention-selection benefit under explicit costs.

Before inference, freeze the contrast construction, candidate passage
selection and primary comparison. Since all current evaluation cohorts have
been inspected, another evaluation on them is exploratory. Confirmation
requires a new published cohort or a prospectively reserved set of tasks.
No new clinical labels or measured outcomes have been created for this design.

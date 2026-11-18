# Hospital chart-question routing study

## Intended workflow

A clinician asks a factual question about a patient's chart. A small on-premises
reader returns a candidate answer with a source. The gateway may retain that
answer, look up an additional source, escalate to a larger on-premises model,
or return an evidence-insufficient message for clinician review. Initial
scope is chart information retrieval. Medication-at-discharge and dated
clinical findings are candidate subgroups.

## Current evidence and decisions

The existing experiments use published fictional charts and derived evidence
selection tasks. They establish intervention complementarity but have not
established a reliable general-purpose learned router. The contrast pilot's
63.1 percent accuracy ties its learned escalation baseline. Confirmation of
a gain over confidence escalation alone would not establish the incremental
value of joint routing. Preserve the failed replication and fixed-action
comparisons in the manuscript.

The immediate paired analysis compares identical items under ordinary and
contrast passage retrieval. Check unchanged-arm predictions as well as
paired retrieval correctness. A positive result still requires an ablation
that removes temporal and negation cues, because their presence in a
retriever does not show that they caused an improvement.

## Evaluation needed for a hospital claim

Freeze the method before final cohort evaluation. Include a strong fixed
reader, a local-only reader, confidence escalation, signed-gain escalation,
and a joint selector with the same evidence access. Treat budgets as
ceilings and report actual model calls. Report local retrieval and feature
computation even when the final action keeps the base answer.

Measure answer correctness, answer coverage, source support, and incorrect
autonomous answers. A refusal reduces coverage and cannot count as a correct
answer on an answerable case. Time retrieval, routing, and model inference
separately, plus end-to-end latency. Measure peak GPU memory on an RTX2080Ti.
Use patient-level splits and uncertainty estimates. Disclose synthetic data,
annotation-assisted subsets, repeated development, and source-label filtering.

A clinical validation stage requires appropriately accessible hospital data
and clinician adjudication of answers and supporting sources. Until those
are available, frame the study as a retrospective feasibility evaluation for
a hospital workflow. Do not claim patient outcome benefit from chart QA scores.

## Completion conditions

A paper-ready method needs a contribution distinguished from joint
retriever/model selection and signed rescue routing, a primary comparison
that includes the strongest escalation baseline, completed cost measurements,
and an independent confirmation. A compiled manuscript and a reproducible
record of positive and negative results are required deliverables.

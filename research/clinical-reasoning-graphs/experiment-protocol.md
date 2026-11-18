# Three-front graph evaluation

## Scope and data

LongHealth is the initial text-only development corpus, pinned to the published
benchmark commit and checksum. The pilot uses the first uniquely answerable
question per patient. A larger development comparison uses a deterministic
question sample and keeps patients together for uncertainty estimates.
This corpus has been inspected in the earlier routing direction. Its results
are development evidence. Clinical graph fidelity needs reference dependencies
and expert review; syntax validity is only a feasibility measure.

All Ada files belong under ~/tah. Reuse cached 1.5B and 3B checkpoints, one
resident model per GPU initially, with no more than four simultaneous GPU
jobs. Do not download new large models or raw imaging data at current free
space. No cleanup outside ~/tah is authorized.

## Front 1: graph generation

Measure valid JSON, bounded graph size, valid node types, valid references,
acyclicity, source requirements, and duplicate or disconnected nodes. Retain
the raw planner output. Report failure rates over every eligible item.
Do not silently replace invalid generated graphs with a hand-built graph.
A predeclared fallback policy can use a direct answer and must count its cost.

Compare question-only generation with generation using the same chart
evidence available to all answer baselines. Medical correctness of nodes
and dependency necessity are separate outcomes from structural validity.
The pilot has no gold clinician graphs. For any later claim of clinical
fidelity, obtain expert reference dependencies or use a guideline with
explicit, verifiable required steps.

## Front 2: effect of graph structure

Use the same model and evidence across direct, direct reasoning, generated
graph, and sequential execution of the same subtasks. Include an all-strong
graph endpoint. Compare graph edges against flattened and order-only
execution while retaining subtasks. Record extra input and output tokens.
Add equal-budget repeated direct reasoning before crediting graph structure
for a gain that may come from extra inference.

## Front 3: node routing

Compare all-small nodes, all-strong nodes, role-based routing, and a
performance-trained router only after per-node model headroom is observed.
Hold the final synthesizer fixed in the main routing comparison. Treat the
pilot's mixed synthesizer experiment as exploratory, since changing it
can explain the result independently of intermediate routing.

Measure final correctness, unsupported answers, model calls, tokens, model
loading and switching time, total wall time, and peak GPU and host memory.
Include planning once for every graph policy. Present accuracy-cost curves
and paired differences against the strongest evaluated baseline. Node
difficulty labels require actual node outputs and final outcomes; persona
names are not competence labels.

## Analysis

Use strict parsed option accuracy as the main endpoint and report parse
failures. Count graph failures in the denominator. Show valid-only results
only as a secondary conditional analysis. Bootstrap patients for paired
comparisons. Avoid interpreting a 20-patient pilot as sufficient evidence
of a population-level improvement. Preserve every measured negative result.

## Expansion decision

Scale from the pilot only after the runtime and prompts work, output parsing
is reliable, and graphs have enough nontrivial dependencies to make the
structure comparison meaningful. If generated graphs collapse to chains,
record that and test richer task types. If graph execution fails to beat an
equal-budget baseline, investigate construction or task suitability before
training a router. The final conclusion must answer all three fronts even
when one or more fail.

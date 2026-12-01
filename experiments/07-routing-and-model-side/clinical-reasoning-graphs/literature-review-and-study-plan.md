# Dynamic clinical reasoning graphs and model routing

## Assessment

Dynamic graph generation and assigning different models to different nodes are feasible, but the combination is already studied directly by RouteGoT and GraphPlanner. A medical application needs a narrower contribution and a controlled evaluation. The most promising candidate from this review is a graph whose nodes have explicit evidence requirements, with model assignment learned from the downstream effect of a node error. This is a hypothesis, not an established gap or result. Dyserve already studies node vulnerability in general workflows, making it an essential comparator.

This is a narrative review through November 18, 2026. Discovery covered dynamic thought graphs, workflow generation, heterogeneous model assignment, medical collaboration, graph pruning, and deployment scheduling. Discovery JSON files retain two broad result sets. The method comparisons below rely on original paper text read during the review. OpenAlex retrieval was rate-limited. The review is not a systematic review with exhaustive database coverage.

## What the supplied paper establishes

Bao et al.'s Clinical Graph of Thoughts, CGoT, addresses neonatal hypoxic-ischemic encephalopathy using MRI and clinical knowledge. It follows clinically designed dependencies among lesion grading, lesion anatomy, unusual lesion locations, injury score, prognosis, and interpretation summary. Earlier outputs become inputs to later tasks. These are explicit intermediate task outputs.

The study contains 133 MRI scans, 749 question-answer pairs, and 133 interpretation summaries. Table 2 reports Gemini-1.5-Flash neurocognitive-outcome accuracy of 56.60 percent and CGoT-Gemini accuracy of 71.73 percent. This is a 15.13 percentage-point difference on that task and configuration. Table 3 compares both clinical knowledge and graph prompting against their ablations. It reports 71.73 with both, 52.43 with knowledge alone, 51.89 with graph alone, and 54.44 with neither. The results support the combined workflow in this domain, with the dataset size and experimental setting limiting broader inference.

The graph is designed around the clinical task. The paper does not demonstrate automatic graph discovery or heterogeneous node-model routing. It supplies raw MRI, derived lesion and anatomy information, and domain knowledge. A graph-only reproduction that omits those inputs would change the method. Table 4 identifies the MRI injury score as an influential intermediate task. Table 5 perturbs intermediate predictions and observes decreasing final accuracy. Those analyses motivate measuring how errors propagate through a graph.

Reference: [Bao et al., ICML 2025](https://proceedings.mlr.press/v267/bao25b.html), Sections 4–5 and Tables 2–5.

## Closest literature

| Work | Verified method or scope | Consequence for our design |
|---|---|---|
| [RouteGoT](https://www.alphaxiv.org/pdf/2603.05818) | Strong planning and synthesis, adaptive lightweight leaf execution, graph expansion under token budgets | Directly overlaps node-level model routing in thought graphs. Must be a central baseline. |
| [GraphPlanner](https://www.alphaxiv.org/pdf/2604.23626) | Workflow generation selects LLM backbone and agent role through an MDP, with heterogeneous graph memory and RL | Generating a graph while assigning models is established. |
| [MasRouter](https://www.alphaxiv.org/pdf/2502.11133) | Cascaded controller chooses collaboration mode, roles, and LLMs | Role-specialized heterogeneous teams alone are insufficient novelty. |
| [AFlow](https://www.alphaxiv.org/pdf/2410.10762) | Automates agent workflow generation | Include a searched reusable workflow when comparing dynamic graphs. Workflow search cost belongs in accounting. |
| [MDAgents](https://www.alphaxiv.org/pdf/2404.15155) | Medical task complexity determines solo or group collaboration, with moderation and knowledge | Adaptive medical consultation predates this direction. |
| [MedPrune](https://www.alphaxiv.org/pdf/2610.06695) | Medical VQA specialist graph with node and edge sparsification | Sparse medical agent graphs are established. Distinguish changing graph structure from changing the actual model. |
| [Sparse multi-stage expert routing](https://www.alphaxiv.org/pdf/2608.21948) | Activates specialists as clinical evidence arrives, retaining evolving case state | Evidence-dependent specialist recruitment is established. |
| [DynaGraph](https://www.alphaxiv.org/pdf/2605.29511) | Shared model with adapters, local patching and subgraph reconstruction | Dynamic repair and consumer-GPU implementation already have precedents. |
| [Dyserve](https://www.alphaxiv.org/pdf/2607.02942) | Joint node model, verification and backend assignment, guided by node vulnerability and live load | Downstream node impact and runtime-aware allocation require a medical-specific extension. |
| [ProgRouter](https://www.alphaxiv.org/pdf/2608.25992) | Online progress-based choice of workflow models | Candidate discovered in abstract search. Detailed implementation comparison remains pending. |
| [MASGR](https://www.alphaxiv.org/pdf/2608.30938) | Structured medical evidence graph with safety arbitration for referral | Candidate discovered in abstract search. Need full reading before claims of separation. |
| [PhysioCircuit](https://www.alphaxiv.org/pdf/2610.33022) | Expert organ graph with controlled edge interventions | Candidate discovered in abstract search. Useful evaluation precedent for graph-edge interventions. |

Reported improvements in these papers are author results. They have not been independently reproduced here. A prompted specialist persona and a separately trained medical specialist model must be recorded as different experimental choices.

## Options considered

**Generate a free-form graph for every question, then use a generic node router.** Easy to implement, with substantial overlap with RouteGoT and GraphPlanner. Planning errors, invented dependencies, and uncontrolled graph growth can dominate the result. Keep this as a baseline.

**Retrieve a reusable task graph and adapt it to the question.** More predictable on four GPUs and suitable for repeated hospital tasks. It needs graph-transfer evaluation to avoid simply memorizing task templates. Compare fixed template, retrieved template, and generated graph under the same model assignments.

**Clinical evidence contracts plus downstream-aware node allocation.** Recommended first candidate. Each node declares the fact it must establish, required source types, dependencies, output schema, and what to do when evidence is missing. Nodes can perform retrieval, extraction, temporal resolution, calculation, or synthesis. Use deterministic execution for exact calculations where appropriate. The graph planner proposes structure, and a validator checks references, cycles, source requirements, and size. A missing clinical fact must be represented as missing evidence rather than filled in by a model.

**Sequential graph revision when a new result arrives.** Practical hospital motivation, but overlaps revision-aware graphs and dependency propagation. This is a later extension after static graph execution works. Recompute affected nodes and their descendants, measuring stale-answer errors and unnecessary work. It needs a benchmark with authentic chronology and labels.

**Multimodal HIE reproduction and extension.** Best conceptual match to Bao et al., but dependent on dataset availability, derived MRI inputs, and viable local vision models. Do not choose it as the first compute target until access and memory fit are verified.

## Recommended first experiment

Use a narrow chart workflow with several verifiable dependencies, such as determining a dated medication status or reconstructing which evidence supports a chart answer. Start with a bounded graph of four to six nodes. This is a provisional workflow choice; dataset support and answer labels must be audited first.

Run a factorial design that changes graph construction and model assignment independently.

1. Direct best-single-model and equal-cost multiple-sample baselines.
2. Fixed clinical graph with the same model at every node.
3. Generated validated graph with that same model.
4. Generated graph with role-only assignment.
5. RouteGoT-style assignment using stronger planning and synthesis.
6. Evidence-contract graph with downstream-aware assignment.

Measure final answer correctness, unsupported answers, graph validity, source support, token counts, wall time, peak GPU memory, and repair/escalation frequency. Hold total inference budget comparable, including planning and verification. A benefit must exceed the strongest fixed or node-routing baseline. Graph generation quality and node routing quality need separate ablations.

For node allocation labels, execute a frozen graph with actual model outputs. Replace one node's output using another model, then recompute downstream nodes. The measured change in final correctness is the node upgrade's value. A locally plausible intermediate answer is insufficient supervision for routing. Use only training cases for generating such labels, and account for replay variance and downstream stochasticity. This extension overlaps Dyserve's vulnerability concept, so explicit clinical evidence contracts and failure propagation must be evaluated as the hypothesized additional value.

## Compute and validity

Use the existing cached Qwen2.5 1.5B and 3B models for initial text feasibility. Record their actual capability and avoid presenting them as independently trained medical specialists. One model per GPU with bounded contexts can fit the four RTX2080Ti budget; measure memory before fixing concurrency. Reserve headroom for model loading in host RAM, which previously required an 18GB job request.

Begin with inference and a small linear or tree-based node selector. Full end-to-end graph RL would add substantial search and training cost before proving graph headroom. Parallelize independent leaf nodes only after the graph validates. Record shared ancestor outputs and isolate sibling prompts to prevent accidental cross-agent answer leakage.

A synthetic or fictional chart study can demonstrate feasibility, but a hospital deployment claim requires accessible real records and clinical review. All existing cohorts have been inspected during the previous direction. Reuse is development evidence. A confirmatory dataset or pre-reserved task group must be selected before tuning.

## Immediate milestones

Read remaining load-bearing candidate papers in full, audit the linked HIE repository and dataset requirements, inspect RouteGoT and GraphPlanner implementations, and select an accessible task with reliable reference answers. Then commit a graph schema, reproducible baseline, and fixed evaluation protocol on the separate reasoning-graph branch. No graph experiment has been launched yet. The new run command is reserved for that baseline implementation.

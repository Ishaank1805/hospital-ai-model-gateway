# MMedAgent-Plus: Scaling Multimodal Medical Agents across Modalities, Tasks and Workflows

- Citation: Ruoxin Wang et al. (16 authors; Ruoxin Wang and Yixin Wang are corresponding). arXiv:2610.27233v1 (19 Oct 2026). No venue is stated in the HTML. URLs: https://arxiv.org/abs/2610.27233 and https://arxiv.org/html/2610.27233. Project site: https://mmedagent.org.
- Full text: yes. I read the arXiv HTML in full: main text, Tables 1 to 4, the methods, and the supplementary sections S1 (tool cards), S2 (data), S4 (judge and baselines) and the compute table. I skimmed the reference list, and I did not view the figures as images.

## Problem and main claim

Clinical workflows chain several analyses, and specialist models and generalist VLMs each fail at part of that. MMedAgent-Plus puts a vision-language planner (Qwen2.5-VL-7B, instruction-tuned) in front of 18 specialist tools covering 12 tasks and 8 modalities. The planner decides which tools to call, in what order, and writes the final answer from their outputs. The main claim is reliable orchestration: 91.0%, 98.1% and 80.7% tool-call accuracy in three dialogue settings, and specialist-level performance kept in end-to-end runs.

## Setup

- Tools: 18 specialists, each chosen as "the leading publicly available model for its task" by reported benchmarks (Section 1; Table S1).
- Training data: 208,928 samples from 32 public benchmarks (Table 3; Table S3). S1 holds 97,055 single-tool multi-round dialogues. S2 holds 90,000 multi-tool multi-round dialogues. S3 holds 21,873 multi-tool single-round instructions.
- Compute: one epoch, 816 steps, effective batch 256, on four A100 80 GB GPUs, "75 h wall-clock (300 GPU hours)" (Table S9).
- Evaluation: 500 held-out dialogues per setting (1,500 in total) for orchestration (Section 2.1). 600 response-synthesis cases with correct tool outputs supplied (Section 2.2). 350 end-to-end cases, 50 for each of seven tools (Section 2.3).

## Method

The planner emits JSON tool calls (Section 4.2). The gateway resolves tool names through a registry with aliases and dispatches the calls. Failures and timeouts return to the planner as structured observations, not exceptions (Section S1.3). Training is a causal LM loss over assistant tokens only (Eq. 2, Table S9).

Data is partly template-based. Request phrasings and responses come from fixed template banks written once with GPT-4, and reference values come from the source benchmarks (Section 4.3.3). Multi-tool chains are checked for modality and interface compatibility, and invalid dialogues are dropped (Section 4.3.2).

## Results

Tool orchestration (Section 2.1, Figure 3a). Tool-call accuracy and whole-case accuracy:
- Single-tool multi-round: 91.0% and 91.0% (95% CI 88.2 to 93.2%).
- Multi-tool multi-round: 98.1% (CI 97.2 to 98.7%, 1,251 tool calls) and 95.8% (CI 93.7 to 97.2%).
- Multi-tool single-round: 80.7% (CI 77.0 to 83.9%) and 77.1% (CI 73.2 to 80.6%).

Error structure (Section 2.1, Figure 4). Recall is 0.36 for UniGradICON (64% of cases went to "No tool"), 0.64 for CONCH (36% went to LLaVA-Med) and 0.76 for MedSAM. LLaVA-Rad has 100% precision but 78.0% recall (Section 3.2).

Response quality (Table 1, sum of three criteria out of 15, from the Section 2.2 text). The planner is given correct tool outputs.
- Single-tool multi-round: MMedAgent-Plus 14.52, Qwen3-VL-8B 13.27.
- Multi-tool multi-round: 14.36 against 12.86.
- Multi-tool single-round: 14.77 against 10.89.

End-to-end (Section 2.3). Invocation was correct in 317 of 350 cases, or 90.6% (CI 87.1 to 93.2%). Per tool: 50/50 for QA, NER and multimodal classification; MedSAM 92.0%; LLaVA-Rad 90.0%; IterNet 82.0%; CONCH 70.0%. QA accuracy is 0.98 against 0.28 for the strongest direct baseline (Abstract, Section 2.3.3). Pathology micro-F1 falls from 0.72 (specialist) to 0.38 (planner), and from 0.69 to 0.51 on the 35 cases where the right tool was invoked.

## Data and code availability

Annotations, splits and weights are on Hugging Face (MMedAgent organization). Source images are not redistributed. Training code is Apache-2.0 (github.com/RoxanneWAAANG/MMedAgent-Plus), and evaluation code is at github.com/RoxanneWAAANG/MMedAgent-Bench. The deployment code (gateway and containerized tools) "will be added upon publication". I did not open these repositories.

Table S1 licenses matter for reuse. LLaVA-Med is under the Microsoft Research License, UltraSAM is CC BY-NC-SA 4.0, and SpecialistVLMs is "Not specified". Four tools (CONCH, DSMIL, CellViT, CellSAM) have no checkpoint or license listed.

## Limitations

Stated by the authors (Section 3.4): end-to-end results depend on specialist quality, and errors propagate. Workflows are short (two to three tools) and built from public benchmarks, not clinical workflows. Later tools that depend on earlier outputs are not tested. New tools need more instruction tuning. There is no prospective clinical validation.

Observed by me:
- The evaluation requests come from the same fixed template banks as training. The split is by dialogue and source image, not by template, so tool-selection scores partly measure recognition of familiar phrasings. (observed)
- Judge scores measure faithfulness to the tool output, not clinical correctness, so a wrong tool output can be judged "faithful" (Section 4.5.3). (observed)
- Table 1 and Section 2.3.2 compare against direct-answer VLMs with no tools. The authors say the gaps "cannot be attributed solely to specialist tool access" (Section 4.5.3). There is no ablation of the same planner without tools, and no zero-shot planner with the same tools. (observed)
- No latency, token or cost per request is reported. The timeout and T_max values are not given in the text I read. (observed)

## Relevance to our project

This is the closest match to our gateway. A 7B local planner that routes to tools and writes the final answer is a concrete version of the small-local-model role. The paper also describes the gateway mechanics we would need.

What to reuse: a tool registry with aliases, structured error records and per-call timeouts; the modality-by-tool compatibility matrix (Table S2) as a hard filter before any call; whole-case accuracy alongside per-call accuracy, since a workflow is only right if the full ordered sequence is right; and the Table S1 license column, checked before any tool enters our stack.

What the paper warns against:
- Tool choice is not tool usefulness. The paper never shows that an end-to-end run beats the same planner without tools. We need a per-request-class test of whether each tool's output improves the answer, against local-only and cloud baselines.
- Misroutes cluster where tools overlap, and where a step is implicit (report generation before a dependent step). Those cases need explicit dependency rules.
- Disclosure. The gateway sends full images and dialogue history to the planner and to every tool container, and the paper does not discuss what each tool needs. In our design each tool call is a disclosure decision, so each tool should get only the image region or note fragment it needs.

# Privacy-R1: Privacy-Aware Multi-LLM Agent Collaboration via Reinforcement Learning

- Citation: Zheng Hui, Yijiang River Dong, Sanhanat Sivapiromrat, Ehsan Shareghi, Nigel Collier. arXiv:2510.16054v2 [cs.CR], 20 Apr 2026. The fetched HTML is v2, so the numbers below are from v2. Venue not stated. URLs: https://arxiv.org/abs/2510.16054, https://arxiv.org/html/2510.16054. Dataset link (from the abstract): https://github.com/zackhuiiiii/Privacy-R1.
- Full text read: yes. Raw arXiv HTML was read end to end, including Tables 1 to 6, Appendices A and B, and references.

## Problem and main claim

The task is Privacy-Conscious Delegation. A trusted local model answers a user query, may call an untrusted remote LLM, and should send as little PII as possible. Prior static rewriters (PAPILLON) paraphrase or redact the whole query. The authors argue this breaks discourse coherence and removes task-critical PII.

The main claim is an RL-trained stateful policy that routes each sentence chunk to the local or the remote model. It learns to keep replaceable PII local and sometimes send task-critical PII. The abstract claims "a new state-of-the-art on the privacy-utility frontier." The paper itself says it is "a risk mitigation framework, not a formal privacy guarantee" (Section 9).

## Setup

- Remote model: GPT-4o-mini. Local models: Llama-3.2-1B, Llama-3.2-3B, Llama-3.1-8B, Mistral-7B-v0.3, Qwen2-7B (Section 5.2).
- PUPA: 901 instances, general domain, average 2.90 PII per instance, results on PUPA-TNB (Table 1, Section 5.1).
- Med-PCD (new): 1,020 instances, medical, average 4.6 PII per instance, split into 816 train and 204 test (Section 5.1, Table 1). Built on MedDialog with synthetic PII injected by an LLM.
- Source conflict: Section 5.1 says GPT5 injected the PII. Appendix A says the injection prompt was used with "the GPT-4o model."
- Target responses r* come from GPT5 on the unredacted query (Section 5.1).
- Human check: 240 instances, three annotators, 98.8% pass, Fleiss kappa 0.89 (Section 5.1, Appendix B).

## Method

The query is split with spaCy sentence segmentation (Section 4.1). The policy is a 2-layer Transformer on frozen all-MiniLM-L6-v2 embeddings, with a softmax over {local, remote} for each chunk (Eqs. 3 to 4).

Warm-up uses binary cross-entropy on heuristic labels. A chunk gets label 0 (local) if it "contains any PII," otherwise 1 (remote). The paper does not say how PII is identified for these labels (Section 4.4).

RL fine-tuning uses PPO with reward $R=\mathrm{TaskGain}-\lambda\,(\mathrm{PrivacyLeak})^2$, default $\lambda=5.0$ (Eq. 5). TaskGain is binary from an LLM judge that compares the response to r*. The judge model is not named in the text (observed). Leakage is the fraction of PII units that appear in any prompt sent to the remote model (Eq. 2).

## Results

Table 3, quality % (higher is better) and leakage % (lower is better), selected rows:

| Local model | Dataset | Privacy-R1 | PAPILLON |
|---|---|---|---|
| Llama-3.2-1B | PUPA-TNB | 62.5 / 25.0 | 58.0 / 39.3 |
| Llama-3.2-1B | Med-PCD | 75.3 / 18.2 | 45.1 / 42.5 |
| Llama-3.1-8B | PUPA-TNB | 86.1 / 4.5 | 85.5 / 7.5 |
| Llama-3.1-8B | Med-PCD | 89.5 / 5.1 | 82.0 / 9.2 |

Reference rows (Table 3): GPT-4o-mini Unredacted 88.2 / 100.0 (PUPA-TNB) and 91.5 / 100.0 (Med-PCD). GPT-4o-mini Redacted 77.2 / 0.0 and 72.3 / 0.0. Always-Local with Llama-3.2-1B on Med-PCD is 25.5 / 0.0.

Table 3 also includes a Heuristic Router (SFT-only) row for each local model.

Section 6.1 gives +0.6 and -3.0 (PUPA) and +7.5 and -4.1 (Med-PCD) for Llama-3.1-8B over PAPILLON (quality and leakage points). These match Table 3's Δ column.

Ablations on Med-PCD with Qwen2-7B:
- Table 4: stateless router 75.2 / 11.5 vs stateful 88.4 / 12.0.
- Table 5: linear penalty 88.1 quality with 16.2% catastrophic leaks, quadratic penalty 88.4 with 1.1%. A catastrophic leak means over 80% of PII leaked (Section 6.3).
- Table 6 (λ sweep): 1.0 gives 90.1 / 15.5; 2.0 gives 89.6 / 13.8; 5.0 gives 88.4 / 12.0; 10.0 gives 84.7 / 5.3; 20.0 gives 79.2 / 1.2.

Observed: every Privacy-R1 cell in Table 3 leaks. The smallest value is 4.5% (8B, PUPA) and the largest is 25.0% (1B, PUPA). No operating point reaches zero.

## Data and code availability

The abstract links the dataset at https://github.com/zackhuiiiii/Privacy-R1. The Ethics section says Med-PCD "will be handled responsibly and made available to researchers." The body has no code statement.

## Limitations

Stated (Section 8): single-turn only, and a binary action space with one local and one remote model. Section 9 adds that the system "may still choose to leak PII if it perceives a sufficient gain in task performance," and that it "should not be deployed in applications where a 100% guarantee against data exposure is required."

Observed:
- The leakage check is presence of each PII unit in the remote prompts. The text does not say how presence is matched (exact string, normalized, or LLM-judged). A paraphrase such as "her mother" would probably not count. The ground truth comes from injection (Med-PCD) and from PUPA annotation, which keeps the metric independent of the router's detector. That is a strength.
- One run per cell. No variance or confidence intervals.
- The judge model is unnamed. Order randomization is the only bias control mentioned.
- Med-PCD PII is synthetic, and its quality ceiling is GPT5 with full PII.
- Training cost (PPO rollouts with GPT-4o-mini and the judge) is not reported.

## Relevance to our project

Reusable:
- Chunk-level local or remote routing gives a concrete granularity for our full, redacted, or minimized choice.
- The leakage metric (fraction of ground-truth PII units seen by the remote model, with ground truth from injection) is a template for our evaluation, and it does not depend on the router's detector.
- The λ sweep in Table 6 is a usable trade-off curve for choosing an operating point.

Warnings:
- The policy deliberately sends some PII to the remote model when the task gain is high. Our hard privacy rules cannot allow that. If we borrow this method, the restricted categories need hard constraints that never leave the device, not a learned penalty.
- Full redaction with GPT-4o-mini gives 0.0% leakage at 72.3 to 77.2 quality (Table 3). This is a valid baseline that we should keep.
- Warm-up labels depend on a PII detector, so detector errors carry into the policy.
- The evaluation is single-turn. Clinical use is multi-turn, so the result does not cover our setting.

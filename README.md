# Privacy-Aware Clinical LLM Routing Through Risk-Adaptive Information Minimization

**Project:** `hospital-ai-model-gateway`  
**Affiliation:** Hospital AI Suite / Centre for Digital Transformation in Healthcare (CDiTH)

---

## 1. Project Overview

In healthcare NLP, optimizing purely for model accuracy, latency, or token cost is insufficient. A medical AI gateway must simultaneously resolve three interdependent decisions:

1. **Which model should process a given clinical request?** (e.g., on-premise open-weight clinical LLM vs. external frontier LLM)
2. **What clinical information does that model actually need to see?** (Risk-adaptive information minimization)
3. **Can the request be processed within permitted privacy constraints without compromising clinical safety?**

Privacy constraints in healthcare are **hard constraints**, not mere soft penalty terms that an optimizer can trade away for lower inference costs or marginal quality gains.

```mermaid
flowchart TD
    A["Clinical Note + Task<br/>(Question, Source Note, Task Category)"] --> B["Clinical Risk & Privacy Analysis<br/>(Required Facts, Sensitive Attributes, Task Risk)"]
    B --> C{"Joint Routing &<br/>Information Selection"}
    
    C -->|"On-Premise Route"| D["Local Clinical LLM<br/>(Full or Minimally Transformed Note)"]
    C -->|"External Route"| E["Approved External Model<br/>(Minimized Sufficient Representation)"]
    C -->|"Violation Route"| F["Reject / Abort<br/>(No Compliant Route Available)"]
    
    D --> G["Output & Policy Verification"]
    E --> G
    F --> G
    
    G --> H["Clinical Verification & Delivery<br/>(Clinical Fidelity · Privacy Leakage · Immutable Audit Trail)"]
```

---

## 2. Core Hypothesis

> **Central Hypothesis:** A gateway that jointly selects a model and minimizes the clinical information disclosed to it achieves a superior privacy–utility–cost trade-off compared to conventional model routing or standalone de-identification.

---

## 3. Proposed Method: Joint Decision Policy

The core algorithmic formulation is the **Joint Routing and Information Selection Policy**:

$$\pi^*(x, t) = \arg\max_{m \in \mathcal{M}, \tau \in \mathcal{T}} \text{Utility}(m, \tau(x), t) - \lambda \cdot \text{Cost}(m, \tau(x))$$
$$\text{subject to} \quad \text{PrivacyRisk}(m, \tau(x)) \le \epsilon_{\text{priv}}, \quad \text{SafetyRisk}(m, \tau(x), t) \le \epsilon_{\text{safe}}$$

* **Input:** Source clinical note $x$, user question/directive $q$, task category $t$.
* **Analysis Stage:** Identifies minimal required clinical facts, flags sensitive attributes/identifiers, and scores task clinical risk.
* **Joint Decision:**
  * **Local Route:** Dispatches full or minimally transformed note to local on-premise clinical model.
  * **Minimized Route:** Distills and masks the note down to the minimum sufficient factual representation before calling an approved external model.
  * **Reject Route:** Refuses transmission if no route satisfies hard privacy and clinical safety constraints.
* **Verification Stage:** Evaluates clinical fidelity, absence of privacy leakage, and writes immutable audit logs.

---

## 4. Experimental Results

### Multi-GPU Neural Benchmark (N=100 Patients, 400 LLM Evaluations)
Evaluated across 4 parallel NVIDIA RTX 2080 Ti GPUs on `Qwen/Qwen2.5-3B-Instruct` using contextual LLM-synthesized narrative notes (`data/summarization_pilot_llm_injected.jsonl`):

| Condition | Description | Avg Input Tokens | Token Reduction (%) | Detected Privacy Leaks | Leakage Rate (%) | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Full Baseline** | Raw note with synthetic identifiers | 537.5 | 0.00% | **54 / 100** | **54.0%** | 0.5687 | 0.3507 | 0.4441 | 9,033 ms |
| **B: Section Minimization** | Pruned to 21 clinical taxonomy sections | 340.4 | **36.78%** | **42 / 100** | **42.0%** | 0.5424 | 0.3058 | 0.4084 | 7,313 ms |
| **C: Entity Redaction** | Contextual entity masking | 550.6 | 0.15% | **0 / 100** | **0.0%** | 0.5818 | 0.3469 | 0.4483 | 8,686 ms |
| **D: Combined (B + C)** | Section pruning + Entity masking | 352.6 | **34.84%** | **0 / 100** | **0.0%** | 0.5516 | 0.3107 | 0.4147 | **7,148 ms** |

### Clinical Fact Preservation & Factual Safety Benchmark (N=400 Evaluations)
Evaluated across all 4 experimental conditions to test whether information minimization discards clinical details:

| Condition | Dosage Recall | Hallucinated Dosages / Note | Negation Conflicts | Factual Consistency Score (0–100) | Critical Safety Errors | ROUGE-L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Full Baseline** | **0.98** | 0.01 | **0** | 56.0 | 0.05 | 0.4441 |
| **B: Section Minimization** | **0.98** | 0.01 | **0** | **83.0** | **0.00** | 0.4084 |
| **C: Entity Redaction** | **0.98** | 0.02 | **0** | 63.0 | 0.01 | 0.4483 |
| **D: Combined (B + C)** | **0.98** | 0.02 | **0** | **85.0** | **0.00** | 0.4147 |

### Key Experimental Insights:
1. **Contextual PHI Leakage Vulnerability**: Without minimization or redaction (Condition A), raw clinical notes leak synthetic patient identifiers in **54.0%** of generated summaries.
2. **Minimization Defense**: Section minimization removes administrative metadata and reduces input tokens by **36.8%**, dropping leakage to **42.0%** and improving latency by **~20%** (7.3s vs 9.0s).
3. **Clinical Fact Preservation**: Dosage recall is maintained at **98.0%** across both minimized conditions (B and D), matching the raw note baseline, with **0 negation conflicts**.
4. **Factual Safety Enhancement**: Pruning administrative clutter actually increases factual consistency from **56.0 to 85.0**, eliminating critical hallucinations by focusing model attention directly on clinical findings.
5. **Verifiable Zero-Leakage (Condition D)**: Combining section minimization with entity redaction eliminates detected identifier leakage entirely (**0.0%**), while maintaining high clinical summary fidelity.
6. **Dual Execution Architecture**: Verified sanitized notes (Condition D) qualify for secure cloud execution via zero-cost auto-routing endpoints (`openrouter/free`), whereas raw clinical notes remain confined to on-premise GPU clusters.

---

## 5. Dataset Audit & Strategy

### Primary Development Dataset: `Asclepius`
* **Scale:** 158,114 examples (`patient_id`, `note`, `question`, `answer`, `task`).
* **Audit Verification:** Completed via `audit_dataset.py` and `verify_patient_overlap.py`. Verified 158,114 unique patients, 0 duplicate notes, 0 missing values, and zero cross-partition overlap.
* **Balanced Tasks:** ~20,000 notes per task across 8 clinical tasks. Summarization selected for pilot benchmarking.
* **Synthetic Injection:** Augmented via `experiments/llm_phi_injector_4gpu.py` using `Qwen2.5-3B-Instruct` to weave realistic synthetic patient identities, MRNs, physician names, and relative contacts directly into the narrative.

---

## 6. Repository Structure

```text
hospital-ai-model-gateway/
├── data/                                         # Curated benchmark datasets
│   ├── summarization_pilot_500.jsonl             # 500-sample balanced baseline
│   └── summarization_pilot_llm_injected.jsonl    # Contextual LLM-synthesized dataset
├── src/                                          # Core Gateway Implementation
│   ├── audit/
│   │   └── audit_trail.py                        # Cryptographic append-only audit trail logger
│   ├── auditor/
│   │   └── privacy_auditor.py                    # Autonomous regex & LLM privacy auditor
│   ├── clients/
│   │   ├── local_client.py                       # On-premise PyTorch/HuggingFace GPU client
│   │   └── openrouter_client.py                  # OpenRouter client targeting openrouter/free
│   ├── evaluator/
│   │   └── clinical_fact_evaluator.py            # Factual consistency, dosage & safety evaluator
│   ├── gateway/
│   │   └── gateway.py                            # Unified Hospital AI Model Gateway service
│   ├── minimizer/
│   │   ├── entity_redactor.py                    # Contextual HIPAA entity redactor
│   │   └── section_extractor.py                  # Flexible medical taxonomy section extractor
│   └── routing/
│       └── joint_policy.py                       # Joint minimization & model-selection policy
├── experiments/                                  # Evaluation harnesses & injectors
│   ├── evaluate_clinical_facts.py                # Clinical fact preservation harness
│   ├── evaluate_neural_llm.py                    # Single-GPU neural benchmark
│   ├── evaluate_neural_llm_4gpu.py               # Parallel 4-GPU evaluation harness
│   ├── llm_phi_injector.py                       # Single-worker LLM PHI synthesizer
│   ├── llm_phi_injector_4gpu.py                  # Parallel 4-GPU PHI synthesizer
│   └── summarization_pilot.py                    # Extractive baseline harness
├── scripts/                                      # Slurm batch submission scripts
│   ├── submit_llm_injection_4gpu.sh              # 4-GPU LLM PHI synthesis job
│   ├── submit_neural_4gpu.sh                     # 4-GPU, 38-CPU neural evaluation job
│   └── submit_neural_pilot.sh                    # Single-GPU pilot script
├── reports/                                      # Benchmark results & metrics
│   ├── clinical_fact_preservation_results.csv
│   ├── clinical_fact_preservation_summary.json
│   ├── neural_4gpu_Qwen_..._llm_injected_results.csv
│   ├── neural_4gpu_Qwen_..._llm_injected_summary.json
│   ├── length_stats.json
│   └── task_distribution.csv
├── audit_dataset.py                              # Dataset audit utility
├── verify_patient_overlap.py                     # Split leakage verification utility
└── README.md
```

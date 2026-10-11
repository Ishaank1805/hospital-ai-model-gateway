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

### Multi-GPU Neural Evaluation (N=100 Patients, 400 LLM Generations)
Evaluated across 4 parallel NVIDIA RTX 2080 Ti GPUs on `Qwen/Qwen2.5-3B-Instruct` using contextual LLM-synthesized narrative notes (`data/summarization_pilot_llm_injected.jsonl`):

| Condition | Description | Avg Input Tokens | Token Reduction | Privacy Leaks | Leakage Rate | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Full Baseline** | Raw note with LLM-woven identifiers | 576.8 | 0.0% | **38 / 100** | **38.0%** | 0.5882 | 0.3634 | 0.4616 | 8.7s |
| **B: Section Minimization** | Pruned to clinical sections only | 463.9 | **11.7%** | **25 / 100** | **25.0%** | 0.5733 | 0.3454 | 0.4466 | 8.1s |
| **C: Entity Redaction** | Contextual entity masking | 577.9 | 0.0% | **0 / 100** | **0.0%** | 0.5804 | 0.3450 | 0.4406 | 8.4s |
| **D: Combined (B + C)** | Section pruning + Entity masking | 470.0 | **11.2%** | **0 / 100** | **0.0%** | 0.5727 | 0.3382 | 0.4351 | **7.9s** |

### Key Experimental Insights:
1. **Contextual PHI Leakage Vulnerability**: When patient names, MRNs, and contacts are woven into clinical narratives by an LLM, standard models leak identifiers into summaries **38% of the time**.
2. **Minimization Defense**: Pruning non-clinical narrative sections immediately eliminates over a third of privacy hazards (**38% $\to$ 25%** leakage) while saving **11.7% input tokens** with virtually identical ROUGE-L fidelity (0.4466 vs 0.4616).
3. **Defense-in-Depth (Condition D)**: Fully eliminates privacy leakage to **0.0%**, achieves the fastest inference latency (**7.9s**), and preserves core clinical utility.

---

## 5. Dataset Audit & Strategy

### Primary Development Dataset: `Asclepius`
* **Scale:** 158,114 examples (`patient_id`, `note`, `question`, `answer`, `task`).
* **Audit Verification:** Completed via `audit_dataset.py` and `verify_patient_overlap.py`. Verified 158,114 unique patients, 0 duplicate notes, 0 missing values, and zero cross-partition overlap.
* **Balanced Tasks:** ~20,000 notes per task across 8 clinical tasks. Summarization selected for pilot benchmarking.
* **Synthetic Injection:** Augmented via `experiments/llm_phi_injector_4gpu.py` using `Qwen2.5-3B-Instruct` to weave realistic patient identities, MRNs, physician names, and relative contacts directly into the narrative.

---

## 6. Repository Structure

```text
hospital-ai-model-gateway/
├── data/                                         # Curated benchmark datasets
│   ├── summarization_pilot_500.jsonl             # 500-sample balanced baseline
│   └── summarization_pilot_llm_injected.jsonl    # Contextual LLM-synthesized dataset
├── experiments/                                  # Evaluation harnesses & injectors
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
│   ├── neural_4gpu_Qwen_..._llm_injected_results.csv
│   ├── neural_4gpu_Qwen_..._llm_injected_summary.json
│   ├── length_stats.json
│   └── task_distribution.csv
├── audit_dataset.py                              # Dataset audit utility
├── verify_patient_overlap.py                     # Split leakage verification utility
└── README.md
```

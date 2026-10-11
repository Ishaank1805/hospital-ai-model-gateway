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

---

## 5. Dataset Audit & Span Alignment Feasibility

### Primary Development Dataset: `Asclepius`
* **Scale:** 158,114 examples (`patient_id`, `note`, `question`, `answer`, `task`).
* **Audit Verification:** Completed via `audit_dataset.py` and `verify_patient_overlap.py`. Verified 158,114 unique patients, 0 duplicate notes, 0 missing values, and zero cross-partition overlap.
* **Synthetic Injection:** Augmented via `experiments/llm_phi_injector_4gpu.py` using `Qwen2.5-3B-Instruct` to weave realistic synthetic patient identities, MRNs, physician names, and relative contacts directly into the narrative.

### Span Alignment Audit for Trainable Text Selection (N=400 Samples)
Audited feasibility of deriving high-confidence evidence spans across the 8 clinical tasks:

| Task | Evidence Recall $\ge 80\%$ | Mean Sentences Needed | Retained Context Size | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Question Answering** | **69.0%** | **3.6** | **25.8%** | **74.2% reduction** |
| **Summarization** | 46.6% | 4.6 | 34.9% | 65.1% reduction |
| **Temporal Info Extraction** | 43.1% | 3.5 | 24.3% | 75.7% reduction |
| **Relation Extraction** | 37.5% | 3.8 | 29.0% | 71.0% reduction |
| **Coreference Resolution** | 23.6% | 4.3 | 29.9% | 70.1% reduction |
| **Abbreviation Expansion** | 13.5% | 4.0 | 24.4% | 75.6% reduction |
| **Paraphrasing** | 11.1% | 4.1 | 30.2% | 69.8% reduction |
| **Named Entity Recognition** | 0.0% | 4.7 | 34.5% | 65.5% reduction |

---

## 6. Trainable Task-Conditioned Clinical Text Selector

Instead of relying solely on static rule-based header pruning, the gateway incorporates a trainable **Task-Conditioned Text Selector**:

```mermaid
flowchart LR
    A["Query + Clinical Note<br/>(Task-conditioned Pair)"] --> B["Biomedical Encoder<br/>(PubMedBERT Base)"]
    B --> C["Token Classification Head<br/>(SELECT: 1 vs DISCARD: 0)"]
    C --> D["Span Assembler<br/>(Source-ordered Evidence)"]
    D --> E["Gateway Context<br/>(~75% Token Reduction)"]
```

* **Backbone:** `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract` (domain-pretrained on PubMed, ~110M parameters).
* **Token Objective:** Evaluates token classification labels on note tokens only (`sequence_id == 1`), masking question and special tokens (`label = -100`).
* **Loss Function:** Class-weighted cross-entropy loss addressing positive token sparsity.
* **Span Extraction:** Extracts contiguous token spans above probability threshold and restores them in original document order.

### Comparative Selection Benchmark (Held-Out Test Set)
Evaluated across extraction methods against aligned gold evidence spans:

| Selection Method | Avg Context Chars | Context Reduction (%) | Span Precision | Span Recall | Span F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Full Note Baseline** | 1,851.0 | 0.00% | 0.2285 | **1.0000** | 0.3623 |
| **2. Rule-Based Section Minimizer** | 1,710.3 | 7.68% | 0.2288 | 0.9298 | 0.3567 |
| **3. Lexical Keyword Selector** | 393.8 | **77.74%** | **0.5138** | 0.5591 | **0.5176** |
| **4. Learned Task-Conditioned Selector (PubMedBERT)** | 721.7 | **60.99%** | 0.3297 | 0.5309 | 0.3837 |

### Task Sensitivity Verification
When presented with the identical clinical note under distinct clinical directives (e.g. *Medication Extraction* vs. *Follow-up Plan*), the trained PubMedBERT selector produces dynamically distinct evidence spans (`selected_spans_identical = False`), confirming that evidence extraction is conditioned on task intent rather than fixed document structure.

---

## 7. Repository Structure

```text
hospital-ai-model-gateway/
├── data/                                         # Curated benchmark datasets
│   ├── selector_train.jsonl                      # Trainable selector training split
│   ├── selector_val.jsonl                        # Trainable selector validation split
│   ├── selector_test.jsonl                       # Trainable selector test split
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
│   │   ├── section_extractor.py                  # Flexible medical taxonomy section extractor
│   │   └── task_selector.py                      # Task-conditioned evidence minimizer module
│   ├── routing/
│   │   └── joint_policy.py                       # Joint minimization & model-selection policy
│   └── selector/
│       ├── dataset.py                            # PyTorch Dataset with offset mapping & token labels
│       └── model.py                              # PubMedBERT token classification architecture
├── experiments/                                  # Evaluation harnesses & injectors
│   ├── audit_span_alignment.py                   # Feasibility audit of Asclepius span alignment
│   ├── evaluate_clinical_facts.py                # Clinical fact preservation harness
│   ├── evaluate_neural_llm.py                    # Single-GPU neural benchmark
│   ├── evaluate_neural_llm_4gpu.py               # Parallel 4-GPU evaluation harness
│   ├── evaluate_selector_spans.py                # Comparative evaluation of selection methods
│   ├── llm_phi_injector.py                       # Single-worker LLM PHI synthesizer
│   ├── llm_phi_injector_4gpu.py                  # Parallel 4-GPU PHI synthesizer
│   ├── prepare_selector_dataset.py               # High-confidence evidence span generator
│   ├── train_selector.py                         # Multi-GPU PubMedBERT training harness
│   └── summarization_pilot.py                    # Extractive baseline harness
├── scripts/                                      # Slurm batch submission scripts
│   ├── submit_llm_injection_4gpu.sh              # 4-GPU LLM PHI synthesis job
│   ├── submit_neural_4gpu.sh                     # 4-GPU, 38-CPU neural evaluation job
│   ├── submit_neural_pilot.sh                    # Single-GPU pilot script
│   └── submit_train_selector_4gpu.sh             # 4-GPU PubMedBERT selector training job
├── reports/                                      # Benchmark results & metrics
│   ├── clinical_fact_preservation_results.csv
│   ├── clinical_fact_preservation_summary.json
│   ├── selector_evaluation_results.csv
│   ├── selector_evaluation_summary.json
│   ├── span_alignment_by_task.csv
│   ├── span_alignment_audit.json
│   ├── neural_4gpu_Qwen_..._llm_injected_results.csv
│   ├── neural_4gpu_Qwen_..._llm_injected_summary.json
│   ├── length_stats.json
│   └── task_distribution.csv
├── audit_dataset.py                              # Dataset audit utility
├── verify_patient_overlap.py                     # Split leakage verification utility
├── requirements.txt                              # Core dependencies
└── README.md
```

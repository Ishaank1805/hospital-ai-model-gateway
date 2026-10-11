# Privacy-Aware Clinical LLM Routing Through Risk-Adaptive Information Minimization

**Project:** `hospital-ai-model-gateway`  
**Affiliation:** Hospital AI Suite / Centre for Digital Transformation in Healthcare (CDiTH)

---

## 1. Research Overview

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

## 2. Research Hypothesis

> **Central Hypothesis:** A gateway that jointly selects a model and minimizes the clinical information disclosed to it achieves a superior privacy–utility–cost trade-off compared to conventional model routing or standalone de-identification.

This hypothesis will be empirically validated through controlled experiments rather than assumed a priori.

---

## 3. Proposed Method: Joint Decision Policy

The core algorithmic contribution is the **Joint Routing and Information Selection Policy**:

$$\pi^*(x, t) = \arg\max_{m \in \mathcal{M}, \tau \in \mathcal{T}} \text{Utility}(m, \tau(x), t) - \lambda \cdot \text{Cost}(m, \tau(x))$$
$$\text{subject to} \quad \text{PrivacyRisk}(m, \tau(x)) \le \epsilon_{\text{priv}}, \quad \text{SafetyRisk}(m, \tau(x), t) \le \epsilon_{\text{safe}}$$

* **Input:** Source clinical note $x$, user question/directive $q$, task category $t$.
* **Analysis Stage:** Identifies minimal required clinical facts, flags sensitive attributes/identifiers, and scores task clinical risk.
* **Joint Decision:**
  * **Local Route:** Dispatches full or minimally transformed note to local on-premise clinical model (e.g., fine-tuned Llama-3-8B / Meditron).
  * **Minimized Route:** Distills and masks the note down to the minimum sufficient factual representation before calling an approved external frontier model.
  * **Reject Route:** Refuses transmission if no route satisfies hard privacy and clinical safety constraints.
* **Verification Stage:** Evaluates clinical fidelity, absence of privacy leakage, and writes immutable audit logs.

---

## 4. Dataset Strategy

To ensure scientific rigor, development, privacy testing, and clinical safety evaluations are strictly partitioned:

### Primary Development Dataset: `Asclepius`
* **Source:** `starmpcc/Asclepius-Synthetic-Clinical-Notes`
* **Scale:** 158,114 examples (`patient_id`, `note`, `question`, `answer`, `task`).
* **Role:** Used for pipeline development, task-specific quality scoring, controlled synthetic identifier injection, and privacy–utility curve analysis.
* **Partitioning:** Strictly partitioned by `patient_id` across train/val/test splits to prevent cross-partition leakage.
* *Note:* Because Asclepius is synthetic, it is used for controlled leakage experiments rather than claiming direct real-world patient re-identification guarantees.

### External Clinical Safety Evaluation: `n2c2 2018 Track 2`
* **Source:** National NLP Clinical Challenges (Harvard DBMI portal; subject to DUA).
* **Scale:** 505 gold-standard human-annotated discharge summaries with medication names, dosages, frequencies, routes, adverse drug events (ADEs), and relations.
* **Role:** Evaluates whether privacy transformations preserve critical medical facts and medication safety attributes.

---

## 5. Experimental Design & Baselines

We evaluate five distinct systems to test whether the proposed joint policy provides genuine empirical benefit:

| System | Name | Routing & Privacy Policy |
| :--- | :--- | :--- |
| **System A** | **Strong-Model Baseline** | Always routes the full clinical note to the strongest available model (e.g., GPT-4o). |
| **System B** | **Task-Based Router** | Routes requests to local vs. cloud models based solely on task category heuristics. |
| **System C** | **De-Identification Baseline** | Removes detected PHI/identifiers using standard scrubbers, then queries a fixed model. |
| **System D** | **Privacy-Constrained Router** | Standard router selecting models subject to privacy restrictions, without adaptive input minimization. |
| **System E** | **Proposed Method** | **Jointly selects the model and the minimum sufficient input representation under hard constraints.** |

> **Evaluation Goal:** System E must empirically outperform Systems C and D. If it does not, the joint formulation will be revised rather than claiming unsupported novelty.

---

## 6. Evaluation Metrics

Evaluations encompass five multidimensional axes:

1. **Clinical Utility:**
   * Task-specific correctness (ROUGE-L, BERTScore, factual precision against reference answers).
   * Preservation of clinically crucial facts (entity retention rate for medications, diagnoses, and lab values).
2. **Privacy:**
   * Identifier leakage rate under controlled synthetic injection.
   * Sensitive attribute disclosure score.
   * Controlled re-identification vulnerability.
3. **Efficiency:**
   * Mean and tail inference latency ($p_{50}, p_{95}$).
   * Financial inference cost per 1,000 queries ($USD).
4. **Clinical Safety:**
   * Negation inversion rate (e.g., changing "patient denies chest pain" to positive assertion).
   * Medication and dosage preservation errors.
   * Temporal inconsistency and unsupported clinical claims.
5. **Trade-off Analysis:**
   * Pareto frontier of clinical utility vs. cost under fixed hard privacy constraints ($\epsilon_{\text{priv}}$).

---

## 7. Project Structure

```text
hospital-ai-model-gateway/
├── .github/                # CI/CD workflows and automated evaluation tests
├── deploy/                 # Docker, Kubernetes, and on-premise deployment configs
├── docs/                   # Extended protocol documentation and DUA guidelines
├── src/
│   ├── gateway/            # API endpoints, FastAPI service, and core configuration
│   ├── routing/            # Joint decision policy, task classifier, and router
│   ├── minimization/       # Risk-adaptive clinical information minimization engine
│   ├── providers/          # Local (vLLM, Ollama) and external (OpenAI) model clients
│   ├── guardrails/         # Clinical safety checks, dosage filters, and de-id
│   ├── evaluation/         # Benchmarking harness, 5-system baseline suite, metrics
│   └── models/             # Pydantic schemas, data representations, and audit types
├── tests/                  # Unit and integration test suites
└── README.md
```

# MedOrchestra: A Hybrid Cloud-Local LLM Approach for Clinical Data Interpretation

- Citation: Lee S, Song H, Lee J, Lee YJ, Lee B, Lim HE, Kim D, Seo J, Kim B. arXiv:2505.23806v1, 27 May 2025. https://arxiv.org/abs/2505.23806 and https://arxiv.org/pdf/2505.23806. No venue is stated in the text.
- Full text: yes. I read the PDF (11 pages with references) through pdftotext. Figures 1 to 3 were not rendered, so Figure 3 counts come from its text labels and the Section 5.4 prose.

## Problem and main claim

Cloud LLMs are strong, but institutional rules keep patient data away from them. Local LLMs keep data on site but are weaker at multi-step clinical reasoning. MedOrchestra splits the work. The cloud model plans the task, writes prompts, and validates them on synthetic cases it generated. The local model runs those prompts on real reports. The claim is that on 100 pancreatic cancer staging reports the hybrid beats local baselines and three specialists. The abstract gives 70.21% on free-text reports and 85.42% on structured reports.

## Setup

- Task: stage pancreatic cancer into four categories: Resectable, Borderline Resectable, Locally Advanced, Metastatic (Section 4.1).
- Data: 100 abdominal CT and MRI reports from one tertiary hospital in South Korea, 2003 to 2018, in Korean and English. 50 were free-text and 50 structured. Only the report body was used, not the Conclusion (Section 4.1).
- Ground truth was mapped from the radiologists' Conclusions by unnamed "domain experts". Three free-text and two structured reports marked indeterminate were dropped (Section 4.1). By my arithmetic that leaves 47 and 48 cases. The paper never states the denominator.
- Human comparators: one gastroenterologist, one surgeon and one radiologist, each reading report bodies alone.
- Cloud model: gemini-2.5-pro-preview-03-25, temperature 0.8. Local model: gemma3:27b-it-qat on Ollama, one RTX 6000 Ada (48 GB), num_ctx 32k, temperature 0.2, JSON output, network-disconnected. The full set took about one hour (Section 4.2).

## Method

The input is a triple T = (task, guideline G, user preferences U) (Eq. 1).

1. Cloud, once. It decomposes the task into subtasks, writes a self-contained draft prompt for each, and writes rule-based synthesis logic L (Eq. 2).
2. Cloud. It generates synthetic inputs and expected outputs per subtask from the guideline (Eq. 3). No clinical data is used.
3. Local. It runs each draft prompt on the synthetic inputs and returns an answer with reasoning (Eq. 4). The cloud model revises prompts from failed reasoning traces until a prompt passes 80% of its synthetic cases (Algorithm 1).
4. Local, per real report. It runs each refined prompt to extract subtask features (Eq. 5), applies L (Eq. 7), repeats five times and takes a majority vote (Section 4.2). Ties go to the higher stage.

Data flow as described:
- Cloud sees the task, guideline, preferences, its own synthetic cases, and the local outputs on them, never real reports (Sections 3.1 to 3.3, Ethics).
- Local sees the real reports, the prompts, the synthetic cases and the synthesis logic L.
- In the study, cloud-written prompts were moved into the isolated environment by hand, as JSON (Section 5.2).

## Results

Table 1, accuracy (%), free-text / structured:
- Local base: 48.94 / 60.40
- Local with guideline: 56.59 / 77.10
- MedOrchestra: 70.21 / 85.42
- Gastroenterologist: 59.57 / 81.25
- Radiologist: 55.32 / 79.17
- Surgeon: 65.96 / 81.25

Table 2, Cohen's kappa against ground truth, free-text / structured: MedOrchestra 0.596 / 0.792; gastroenterologist 0.444 / 0.735; radiologist 0.469 / 0.709; surgeon 0.571 / 0.733.

- Section 5.1: MedOrchestra beats the two local baselines by 21.3 and 13.6 points on free text, and by 25.0 and 8.3 points on structured text.
- Section 5.4, Figure 3: on free text, MedOrchestra was right where the expert majority was wrong in 10 cases, and the reverse in 9. On structured text, 4 cases each way.
- Section 5.3: 19 of 19 structured Stage 4 cases were correct. Speculative wording ("likely", "suspicious for") was read as definitive, causing overstaging.

No ablation separates decomposition, the refinement loop, or majority voting.

## Data and code availability

The dataset is not released, for institutional and privacy reasons (Section 4.1). The text releases no code, prompts or synthetic test cases. One model is a preview build (Section 4.2).

## Limitations

Stated (Limitations and Ethics): one institution and one disease; the framework "may struggle" where guidelines are ambiguous; local models still lag on temporal and inferential reasoning; 20 to 30 percent of free-text reports lacked detail outside the Conclusion; manual prompt transfer; repeat count not validated; overstaging; risk of autonomous use.

Observed:
- Sample size. With about 47 and 48 cases, the free-text lead over the best expert is about 2 cases (70.21 against 65.96). The abstract's "clear superiority across all settings" overstates a 4.17-point structured margin, which is 2 cases against two experts. No confidence intervals are given.
- Denominators. Nine of the twelve percentages fit a count out of 47 or 48. The three local-baseline values (56.59, 60.40, 77.10) fit no such count, and I found no fit for averages over up to ten repeats. The paper does not say how baselines were aggregated.
- Reference standard. Ground truth came from unnamed experts reading the Conclusion, with no agreement check. Each human comparator is one reader, so "outperforms experts" means three people on 100 reports.
- Outcome logic L is applied locally but never validated on its own. Synthetic validation tests prompts, not the rules.
- Synthetic cases and expected outputs come from the same cloud model that wrote the prompts. Validation therefore checks agreement with that model's reading of the guideline, not with real reports. The 80% threshold is not justified.
- Prompt generation is not reproducible (preview model, temperature 0.8), and no run-to-run variance, token count or cloud cost is reported.

## Relevance to our project

- Privacy tier. The cloud model handles only tasks with no patient data, and the local model handles every data-bearing step. This is the closest published analogue to "send the task, not the note". It is an architectural claim, not a measured disclosure level. The paper measures no leakage and has no redacted or minimized tier.
- Gate before deployment. Validate each new subtask prompt on synthetic cases with expected outputs, and promote it only past a pass rate (Algorithm 1). Our router should apply the same gate before a new task type reaches the local tier.
- Disclosure minimization (our idea, not the paper's). Fixed subtasks could each receive only the report span they need.
- Warnings:
  - Routing here is per task, fixed at design time. Our gateway routes per request, which this paper does not address.
  - Synthetic validation can pass while real reports fail, as the overstaging result shows. Our gate needs held-out real-distribution data kept inside the hospital.
  - Manual prompt transfer is a burden the authors name. A design that needs a human to move artifacts cannot route per request.
  - The evidence is one task, 100 reports, one institution and a preview model, so the superiority claim does not carry over.

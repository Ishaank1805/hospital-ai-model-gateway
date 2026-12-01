# VILA-M3: Enhancing Vision-Language Models with Medical Expert Knowledge

- Citation: Vishwesh Nath et al. (25 authors, NVIDIA; first author Vishwesh Nath). CVPR 2025 (venue from the task brief; the arXiv HTML does not state it). arXiv:2411.12915v3 (cs.CV, 4 Mar 2025). URLs: https://arxiv.org/abs/2411.12915 and https://arxiv.org/html/2411.12915. Code is linked from the paper as the Project-MONAI/VLM repository (Section 4.2 footnote; the HTML also links a Hugging Face model page and a demo).
- Full text: yes. I read the arXiv HTML in full, including Tables 1 to 13, Sections 3 to 5, and the supplementary sections 6 to 9. I did not open the repository or view figures as images.

## Problem and main claim

Generalist VLMs and medical VLMs such as Med-Gemini miss fine image detail that narrow expert models capture. VILA-M3 adds a fourth training stage: instruction tuning on medical data that teaches the model to call expert models (VISTA3D for CT, BRATS for brain MRI, TorchXRayVision for chest X-ray) and then use their output. The headline claim is an average improvement of about 9% over Med-Gemini and about 6% over task-specific models (Abstract). That average is on the Table 1 "Tot. Avg" column.

## Setup

- Model: VILA with 3B, 8B, 13B and 40B variants (Section 4.1). Training: 2 epochs on up to 128 A100 80 GB GPUs; 5.5 to about 21 hours (Table 2).
- Data (Section 3.3): SLAKE and PathVQA; ChestX-ray14 and CheXpert for classification; MIMIC-CXR v2.1.0 for reports. Trigger data from VISTA3D, BRATS and TorchXRayVision (Table 8).
- Experts (Section 3.2): VISTA3D for CT (127 classes), MONAI BRATS for brain MRI, and a TorchXRayVision ensemble of 18 CXR pathology classifiers (about 1.5 GB).

## Method

The model emits a keyword and argument, for example <VISTA3D(hepatic tumor)>. The list of available expert models, with model cards, is in the system prompt (Section 3.2, Figure 1). The expert result comes back as a user turn. Segmentation masks are re-tokenized into a text description. Classification output is a yes/no list over the 18 diseases. Trigger training data is built by running the experts on existing scans and turning the output into dialogue (Section 3.3, Section 6.3). Triggers are learned, not chosen by a separate router.

## Results

Table 1 (accuracy or F1). Columns are VQA (Rad, MIMIC, SLAKE, Path), report generation (BLEU-4, ROUGE), classification (X-ray14 F1 and CheXpert F1) and "Tot. Avg".
- Med-Gemini (1.5T): 78.8, 78.6, 84.8, 83.3, 20.5, 28.3, 46.7, 48.3, Tot. Avg 55.7.
- Task-specific SOTA: 84.2, -, 86.8, 91.7, 15.4, 30.6, 50.0, 51.5, Tot. Avg 58.6.
- VILA-M3 (3B): 78.2, 82.4, 79.8, 87.9, 20.2, 31.7, 51.3, 60.8, Tot. Avg 61.5.
- VILA-M3 (8B): 84.7, 82.1, 82.7, 91.0, 21.1, 32.0, 48.9, 61.6, Tot. Avg 63.0.
- VILA-M3 (13B): 80.5, 86.4, 83.2, 91.0, 21.6, 32.1, 51.2, 61.5, Tot. Avg 63.4.
- VILA-M3 (40B): 90.4, 81.9, 84.0, 92.7, 21.6, 32.2, 51.3, 61.0, Tot. Avg 64.3.

Expert feedback, with and without (the paper's own labels). These are the only with-versus-without comparisons.
- Table 5, ChestX-ray14 average (fracture, pneumothorax, lung opacity). GPT-4o 33.1 (no expert). TorchXRayVision alone 50.0 (expert). VILA-M3 without expert 48.4, 45.8, 49.9, 47.1 (3B, 8B, 13B, 40B). With expert 51.3, 50.8, 51.2, 51.3.
- Table 6, CheXpert average (five conditions). Without expert: 57.4, 61.4, 55.8, 59.4. With expert: 60.7, 60.5, 61.5, 61.0. The 8B model is lower with expert (60.5 against 61.4).
- Table 4, MIMIC-CXR report generation. BLEU-4 without and with expert: 3B 19.7 and 20.2; 8B 21.4 and 21.2; 13B 21.4 and 21.6; 40B 21.6 and 21.6. ROUGE: 31.4 and 31.7; 32.2 and 32.1; 32.1 and 32.1; 32.2 and 32.2. GREEN: 39.4 and 39.1; 39.8 and 39.7; 39.3 and 39.3; 39.2 and 39.2. Differences are at the second decimal place or lower, apart from small BLEU gains.
- Table 13 (40B, per finding): GREEN improves for most findings (Atelectasis 35.93 to 36.56), but Pneumothorax falls from 30.02 to 27.71.
- Section 4.5 (Figure 3): one qualitative tumor example. No quantitative segmentation result is reported.

Statistics (Tables 11 and 12, McNemar against GPT-4o): significant in most cells. The 8B fracture and pneumothorax cells are not (p = 1.3e-1 and 3.1e-1).

General capability (Table 3, 11 benchmarks, average): VILA1.5 8B 71.1 against VILA-M3 60.5; VILA1.5 40B 75.5 against VILA-M3 52.2. Section 4.4 reports drops of 7, 11, 4 and 23% for 3B, 8B, 13B and 40B. Relative drops from the Table 3 averages differ (about 15% for 8B and 31% for 40B).

Trigger accuracy, expert error rates and triggered-call latency are not reported. Table 9 gives VRAM and speed without experts: 3B 7 GB and 41 tokens/s; 40B 77 GB and 9 tokens/s.

## Data and code availability

The paper links code (Project-MONAI/VLM), Hugging Face models and a demo. I did not check the repositories. The VQA, classification and report training sets are public. Expert models are public. The paper does not say whether the LLM-refined report text or the trigger conversations are released.

## Limitations

The paper has no limitations section. Its discussion (Section 5 and Section 9) names RAG as future work, a multi-agent framework in which experts decide whether to consult other experts, and the need to "carefully curate data".

Observed by me:
- Table 5 and 6 gains are about 1 to 3 points, and the 8B model is worse with expert on CheXpert. (observed)
- The "with expert" setting at inference is not defined. It may mean expert output was supplied, or that the model was trained on expert conversations. (observed)
- Section 4.4 degradation percentages do not match Table 3. (observed)
- Table 1 "Tot. Avg" averages unlike tasks and metrics. (observed)
- Expert trigger correctness and harm from a wrong expert are not measured. (observed)

## Relevance to our project

The design is the reusable part. The expert list with model cards sits in the system prompt, the model emits a keyword and argument, and the result returns as a plain message. Each expert is a small, auditable interface, and Table 9 gives concrete VRAM and speed numbers for local deployment.

The evidence is weaker than the framing. On ChestX-ray14 the expert alone scores 50.0 and the VLM with expert scores 51.3 at 3B. A gateway step should be judged against both the expert alone and the model alone.

Privacy and reliability: the central comparison put expert text into a GPT-4o prompt, and GPT-4o refused more than half the images (Section 8.3). Any cloud-routed design that puts medical text in the prompt needs refusal and failure rates measured per model before routing.

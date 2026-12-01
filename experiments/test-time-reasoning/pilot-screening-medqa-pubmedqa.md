# Routing and adaptation pilot screen

All reported GPU runs used Ada with cached Qwen2.5 Instruct checkpoints. The MedQA pilot partitions used the same pinned four-option mirror, with examples from the graph studies excluded. PubMedQA used the authors' official 500-item test split. These are benchmark studies.

| Experiment | Comparison | Observed difference | Run |
|---|---|---:|---|
| MedQA latent routing, 120 questions | Hidden-state ridge vs confidence at 25% upgrade quota | +1.7 percentage points, 95% interval −4.2 to +7.5 | 9d27b829-1e89-4012-b3c6-87d8c5e230c4 |
| MedQA latent routing, 500 disjoint questions | Frozen method vs confidence at the same quota | −1.4 points, interval −4.6 to +1.8 | 184973d6-db2d-47e8-ba69-186bc93f066e |
| MedQA demonstrations, 120 questions | Lexical or option-aware retrieval vs plain | −5.0 and −7.5 points | 5cf374a4-d262-4ea4-9a83-c4cb6e923a92 |
| MedQA answer-order correction, 233 disjoint questions | Four-order voting or logit averaging vs plain | −0.9 and −3.4 points | 12201c87-c59d-4f79-a641-b68431ffb281 |
| PubMedQA transfer, 500 questions | MedQA-trained latent router vs confidence, random, and keep-small | 60.8% vs 58.0%, 61.4%, and 65.6% | 2767bb1b-668c-4807-b2fa-2c66d2d2f2d0 |
| PubMedQA encoding, same 500 questions | 3B vs 1.5B across constrained scoring formats | −6.4 to −52.6 points | 01ca665a-5904-4e98-b35f-e66a911de36d |
| PubMedQA adaptation, same 500 questions | Adapted 3B literal readout with 256 labels vs frozen 3B and frozen 1.5B | 58.0% vs 17.8% and 70.4% | 3a3862a8-fa72-4996-9db7-1db1339a18fc |

The strongest finding is a baseline sensitivity audit. The 3B model chose “maybe” on 448 of 500 items with direct word scoring. Calibrating the class bias with 16 labels improved its accuracy by 38.6 points relative to that scoring setup. The adapted model still trailed the best frozen 1.5B baseline. Conversely, the strongest frozen 1.5B format had 70.4% accuracy and 50.9% macro recall, with 1.8% recall on “maybe.” Overall accuracy hides substantial class imbalance in the errors.

The in-domain routing run f4084deb-684b-482a-b567-efd9644fb54d used disjoint 250-example partitions for readout adaptation and router training. The optional logit router scored 70.2% with 17 escalations, confidence scored 66.4% with 125, and keeping the small model scored 70.4% with zero. The 125-escalation oracle scored 76.8%. PubMedQA was already examined during screening, so a favorable result needs confirmation on a fresh dataset or with an untouched model family.

The screening results do not establish a gain over a competitive baseline. Hypotheses about JEPA-style objectives, backbone LoRA, and test-time weight updates remain untested.

## Class-balanced routing

On the same 500 PubMedQA items, class-weighted routing and confidence routing both recovered 8 of 55 “maybe” cases, versus 5 for the class-balanced 1.5B baseline and 1 for untouched 1.5B. Class-weighted routing scored 51.2% macro recall and 64.6% accuracy, compared with 51.4% and 66.2% for confidence routing at the same 125 calls. Its macro-recall gain versus class-balanced 1.5B was +0.7 percentage points (paired stratified bootstrap interval −1.6 to +3.3). The 125-call hindsight oracle reached 61.0% macro recall and recovered 15 of 55 “maybe” cases. Run 857230ed-9b88-436e-9e72-20f95749412e.

The PubMedQA results use one checkpoint family and a repeatedly examined test split. Confirmatory work should use an untouched evaluation set and additional model families. A format-robust model-selection audit is supported as a research direction. The tested policies have yet to establish a positive routing result.

## MedMCQA extension

The extension used disjoint slices from the labeled MedMCQA validation set and cached models on Ada. The test sets are internal holdouts of the public validation split.

| Pilot | Result | Run |
|---|---|---|
| Scoring formats and model selection, 135 held-out items | Best fixed model 49.6%. Subject and lexical routers tied it at 33 switches. Hindsight oracle 60.0%. | 509e363d-75f6-472f-afd7-7148a13c1322 |
| Rank-4 backbone adaptation on 64 development examples | Adapted 1.5B lost 10.4 points versus frozen 1.5B (95% interval −18.5 to −2.2). | b1615181-5a64-48b0-b376-f0df53c96d83 |
| Short rationale screen, 80 items | 48-token rationale +10.0 points vs direct (95% interval +2.5 to +18.8). | abe78fa2-9586-4c35-a8c8-793e2f925245 |
| Short rationale confirmation, 240 disjoint items | +4.6 points (95% interval −0.8 to +10.0). Confidence and random selection both scored 54.2% at 60 rationales. | c1ab926d-155b-4c21-be0f-4b2870850ce3 |
| Learned rationale allocation, 80 discovery and 240 evaluation items | Best lexical selector 54.6% vs confidence 54.2%, +0.4 points (95% interval −3.3 to +4.2). Hindsight oracle 63.3%. | 89291d56-9adb-4606-a430-8b0381e7dbfb |

The replay used a different random cohort from the GPU confirmation, yielding 53.8% for random allocation in the replay. All learnable replay features were fit using only the 80-item discovery cohort. The named lexical policy had the best observed result among several exploratory variants.

The short rationale is useful as a strong experimental baseline. The experiments have yet to establish a reliable benefit from deciding who receives it at a fixed additional inference budget.

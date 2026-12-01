# Medical specialists and multimodal tool evidence

## Text specialist routing

Both 3.8B MediPhi checkpoints were downloaded to Ada home under ~/tah and evaluated on one RTX 2080 Ti. On the first 137-question MedMCQA holdout, both scored 49.6% with fixed letter scoring. The development-selected format scored 36.5% for MedWiki, and routing using that format underperformed Instruct. Run e8b2ca1c-6564-4496-99a7-82dd42b9c875.

On a disjoint 136-question holdout with the same fixed letter scoring, MedWiki scored 54.4%, and Instruct and Qwen 3B each scored 47.1%. Instruct rescued 3 and regressed 13 MedWiki decisions. The MediPhi-only oracle improved by 2.2 points. Run 2382c13a-8f8e-49a2-b453-9777be724ab5.

A cross-family replay gave the subject router 54.4%, the confidence-bin router 53.7%, and the question-similarity plus confidence router 51.5%, using 34 switches each. The last policy was 2.9 points below fixed MedWiki (paired interval −6.6 to 0.0). The 34-switch hindsight oracle reached 77.2%, using three alternatives and ground-truth correctness. Its headroom is an upper bound for this cohort. Run d1f3d5fb-cac7-4812-bf05-5ed8ace7a64b.

## Multimodal tool and evidence pilots

On 107 MedCTA tasks, the most frequent reference chain achieved 64.5% first-tool accuracy and 56.1% exact-chain accuracy, ahead of the tested modality and question-similarity heuristics. Run b4d794d7-4e3c-4a85-a1e8-82f6e5cb199f.

Recorded evidence replay on 104 cases increased reference-phrase coverage from 3.8% with the question alone to 26.0% with descriptions and 27.9% with both descriptions and OCR. Adding OCR gained 1.9 points (paired interval −3.8 to +7.7), with five rescues and three regressions. Under a 26-call ceiling, the keyword gate gained 1.0 point and the hindsight oracle 4.8 points versus descriptions alone. Runs 033e8d35-db04-465d-b50f-b62b5bd51be8 and 9ca9ee14-fc13-4af6-ae41-d0b266c59ca0.

The replay measures phrase coverage and uses recorded evidence. It provides no live segmentation or pathology measurements. Live OCR remains unevaluated after a missing executable and an HTTP 502 from the image viewer. A direct Parquet retry is prepared in commit 73ebc90.

## Early-layer probes

The offline probe screen trained on 305 MedMCQA questions and evaluated on 153. The one-third-depth error probe scored 50.3% at 38 switches, versus 45.8% for fixed MedWiki, 48.4% for final-confidence routing, 49.0% for random routing, and 49.7% for fixed Instruct. The nonlinear gain head scored 42.5%. Run e55e55b3-7c38-4ec8-a125-b76fade8290a.

On 459 disjoint MedMCQA cases, a frozen threshold stopped MedWiki at layer 10 on 106 cases. Accuracy was 60.3% for the early probe, 59.9% for fixed MedWiki, 59.3% for fixed Instruct, 58.6% for final-confidence routing, and 60.8% for random routing at the same switch count. The probe's paired gain versus random was −0.4 percentage points (95% interval −2.4 to +1.5). Run a28e81b6-ce06-4cfa-9694-42b6b6f8b64e.

Mean warm forward-pass time was 43.1 ms for early routing and 49.1 ms for full-pass confidence routing, a 12.1% reduction. Fixed MedWiki took 39.9 ms. These estimates sum separately measured warm forwards and exclude tokenization, loading, and model-switching overhead. The timing comparison measures the benefit of stopping MedWiki early relative to finishing its pass. An equally early random routing timing control was not measured.

The Fugu-inspired replay trained a soft-reward worker selector on 305 MedMCQA examples and evaluated it on 153 already examined examples. The linear head scored 41.8%, ridge scored 45.8%, fixed MedWiki scored 45.8%, and the one-worker hindsight oracle scored 81.0%. This measured worker selection from cached activations. Run b784c979-3eb2-433a-91ba-74b8b2ae0afd.

On 398 LongHealth questions from 20 patients, an early activation probe trained to select chart retrieval or model escalation scored 60.6%, exactly matching the fixed accept policy. Combining the activation probe with structured features scored 61.8%, versus 62.8% for random allocation, 60.1% for confidence, and 63.1% for the structured signed-swap cascade. The hindsight oracle reached 77.6%. The routed policies each used 98 retrievals and 98 escalations. The early probe's difference versus confidence was +0.5 percentage points (patient-bootstrap 95% interval −2.5 to +3.5). This was patient-held-out offline evaluation on a previously studied cohort. Run bb8e8687-b9ca-46e7-8f5e-9b3dfe17f405.

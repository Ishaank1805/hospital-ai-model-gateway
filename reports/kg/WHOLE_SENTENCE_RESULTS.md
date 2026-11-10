# Historical whole-sentence experiments

Archived before the final mention-based report. Later results are in the root RESULTS.md.

# Knowledge-graph EMR context selection

**Current work: the mention-based `conservative65` system has passed development and is undergoing independent confirmation on2,000 unused records.** Development removes31.0% of context with F1 .4968 versus .5016 for full notes; difference-.0048,95%CI[-.0147,.0052]. This is not yet a held-out success. The [current method, failed development revisions and independent concept-name diagnostic](../../reports/kg/MENTION_STUDY.md) are documented separately while confirmation finishes. The historical results below remain unchanged.

**Completed whole-sentence study, 2026-11-10: the quality-preservation target failed.** The first policy removes 36.8% of test context but loses 2.12 SQuAD F1 points against full notes, 95% CI [-3.10, -1.13]. On the shift cohort it removes 36.5% and loses 3.34 points, CI [-4.51, -2.17]. Independent confirmation of the refined policy on 1,920 notes removes 31.7% but loses 2.35 points, CI [-2.95, -1.73]. No graph benefit is demonstrated. A separate mention-grounding prototype now investigates the representation assumption; it has not established QA preservation. The original positive goal remains unachieved.

## What was built

`kg_selector/` is a standalone extractive selector. It receives a question and a clinical note or structured EMR, then returns selected original text, character spans and retrieval features. It does not generate a medical answer or summarize the conversation. It uses no trained evidence-selector checkpoint and is separate from the web app and the gateway router.

The legacy source is preserved at [`ported/legacy_54fa835`](../../ported/legacy_54fa835/provenance.json), originating from commit `54fa8353679b92be50a303cbd83445728464ec6e`.

The implemented improvements are:

- Revision-pinned, greedy query extraction with JSON field validation, explicit failure records, deduplication and a generation-logit check for numerical failures. Qwen2.5 and Qwen3.5 use the same improved prompt; Qwen3.5 thinking is disabled.
- Batched SapBERT/FAISS concept mapping, diagnostic-relation SNOMED traversal, two-hop limits, bounded fan-out and seed-similarity weights discounted by graph distance. These weights are not calibrated clinical probabilities.
- A transparent sentence score combining direct semantic similarity, within-record lexical coverage and graph matches. A no-graph ablation removes the graph term while retaining the other components.
- Whole-sentence token budgets and original source order. Selected dates, values, units and negation are kept as written. When heading matches exist, pure broad requests return only requested-category spans, retaining them all even above budget and reporting overflow.
- A prose-note adapter for the Asclepius evaluation and a structured-EMR projection that preserves repeated dated observations, symptom duration and available units/route/frequency fields.

Broad categories are recognized through explicit headings. If no requested heading is found, the method falls back to ranked retrieval; it cannot guarantee category-exclusive selection on unstructured prose. The graph fan-out cap uses CUI order, not a learned clinical neighbor rank. Retrieval is not de-identification and is not a guarantee that omitted information is clinically unnecessary.

## Comparable data and reader

Ishaan's latest branches were fetched and the disclosure-menu experiment reviewed at `origin/ishaan-exp/menu`, commit `12c11da9b9164e9f03c99414c3135b0f1e4192d5`. Its newer data uses **Asclepius synthetic discharge notes**, not the two structured legacy example patients.

| Cohort | Patients | Use in this experiment |
|---|---:|---|
| Development | 80 | Twenty patients per question type, chosen by SHA256(patient ID) from the pinned calibration cohort |
| Test | 800 | Frozen-method evaluation, 200 per type |
| ID-band shift | 600 | Frozen-method evaluation, 150 per type |

The four types are patient facts, timelines, relations and terminology. Only the 80 development patients were used to revise or select this method. The source cohort contains 2,400 calibration patients; the remaining calibration patients are not evaluation patients here. Test and shift IDs are disjoint from development. An ID-band shift is not a new-hospital domain test.

The exact cohort hashes are in [`data/menu_sets.lock.json`](../../data/menu_sets.lock.json), the construction details in [`data/menu_sets.manifest.json`](../../data/menu_sets.manifest.json), and import provenance in [`ported/ishaan_12c11da/provenance.json`](../../ported/ishaan_12c11da/provenance.json).

All answer conditions use the same pinned **Qwen2.5-3B-Instruct** reader, Ishaan's fixed system/user prompts and scoring helper, greedy decoding, FP16/SDPA, batch size eight, and at most 100 new tokens. Answers are regenerated on Ada rather than combined with upstream workstation predictions. Model revisions are in [`kg_selector/models.json`](../../kg_selector/models.json).

## Frozen method and development findings

The final development rule selects the smallest average token share among candidates losing at most 0.02 mean SQuAD F1 against their same-run full-note control. It compares Qwen2.5-1.5B and Qwen3.5-2B extraction at budget fractions 0.35, 0.50 and 0.65.

The frozen model/budget choice is **Qwen2.5-1.5B, budget 0.65, no extra relative score cutoff**, written at `2026-11-09T21:35:40Z` before held-out inference. See [`frozen.json`](../../reports/kg/20261110-kg-budget/frozen.json). A subsequent code audit corrected pure broad requests so they cannot fill unused budget with unrelated categories. This was recorded in [`broad-policy-freeze.json`](../../reports/kg/20261110-kg-budget/broad-policy-freeze.json) before any held-out contexts or answers existed. No development case triggered that branch under either extractor, so all development choices remain unchanged. Dedicated broad-request fixtures cover the behavior; the development cohort does not establish broad-request quality.

| Development condition | SQuAD F1 | Context removed |
|---|---:|---:|
| Full note | 0.4865 | 0.0% |
| Improved KG, Qwen2.5, 0.65 budget | 0.4840 | 36.3% |
| Improved KG, Qwen3.5, 0.65 budget | 0.4835 | 36.1% |
| Replayed PubMedBERT 0.5 | 0.4873 | 73.7% |

Source: [`summary-dev.json`](../../reports/kg/20261110-kg-budget/summary-dev.json). These are selection-set results, not evidence of generalization or statistical superiority. Qwen3.5 did not improve the point estimate enough to favor it and was slower on this hardware. The trained PubMedBERT control remains a strong compression baseline; this experiment does not assume the graph method beats it.

Two earlier attempts are retained. The initial FP16/eager extraction attempt emitted repeated exclamation marks and is marked invalid in [`20261110-kg-v1`](../../reports/kg/20261110-kg-v1/STATUS.md). SDPA and numerical checks corrected the smoke tests. The first valid development policy used a relative score cutoff of 0.65, which retained only 29.1% of notes even at a 0.65 budget and lost 0.0421 F1 at its best configuration. It was rejected before held-out inference. Its outputs and source snapshot remain in [`20261110-kg-main`](../../reports/kg/20261110-kg-main/STATUS.md). Removing that additional cutoff produced the final development result above. Both development passes used the same 80 patients; the selected policy must still pass independent evaluation.

## Held-out evaluation

The first run directory is [`reports/kg/20261110-kg-budget`](../../reports/kg/20261110-kg-budget). All 800 test and 600 shift patients and all seven methods are complete. All 9,800 raw SQuAD scores and both complete summaries, including bootstrap intervals, were recomputed locally from the saved predictions and references.

| Test condition | SQuAD F1 | Context removed | F1 difference versus full, 95% CI | Severe degradation |
|---|---:|---:|---:|---:|
| Full note | 0.5146 | 0.0% | 0 | 0.0% |
| PubMedBERT 0.5 | 0.4921 | 73.1% | -0.0225 [-0.0332, -0.0111] | 5.50% |
| Adapted legacy | 0.4145 | 68.5% | -0.1001 [-0.1133, -0.0866] | 19.88% |
| Improved KG, 0.65 | 0.4933 | 36.8% | -0.0212 [-0.0310, -0.0113] | 4.88% |
| No graph | 0.4938 | 36.8% | -0.0208 [-0.0306, -0.0109] | 5.00% |
| Random matched | 0.4720 | 37.0% | -0.0426 [-0.0536, -0.0321] | 8.88% |
| Lead matched | 0.4654 | 36.8% | -0.0491 [-0.0605, -0.0387] | 9.38% |

Sources: [`summary-test.json`](../../reports/kg/20261110-kg-budget/summary-test.json), [`comparisons-test.json`](../../reports/kg/20261110-kg-budget/comparisons-test.json). The KG gain over adapted legacy is +0.0789 F1, CI [0.0653, 0.0928], at a larger retained context. KG minus no graph is -0.00045, CI [-0.00242, 0.00162], so a graph contribution is not shown. PubMedBERT has similar observed F1 with much greater compression; KG minus PubMedBERT is +0.00123, CI [-0.00980, 0.01264]. These results do not justify claiming that KG is the better minimizer.

| ID-band shift condition | SQuAD F1 | Context removed | F1 difference versus full, 95% CI | Severe degradation |
|---|---:|---:|---:|---:|
| Full note | 0.5060 | 0.0% | 0 | 0.0% |
| PubMedBERT 0.5 | 0.4718 | 73.2% | -0.0341 [-0.0479, -0.0204] | 8.67% |
| Adapted legacy | 0.4185 | 68.3% | -0.0875 [-0.1037, -0.0714] | 17.83% |
| Improved KG, 0.65 | 0.4726 | 36.5% | -0.0334 [-0.0451, -0.0217] | 7.33% |
| No graph | 0.4740 | 36.5% | -0.0319 [-0.0436, -0.0204] | 7.00% |
| Random matched | 0.4657 | 36.7% | -0.0403 [-0.0532, -0.0267] | 8.67% |
| Lead matched | 0.4609 | 36.4% | -0.0451 [-0.0592, -0.0308] | 9.50% |

Sources: [`summary-shift.json`](../../reports/kg/20261110-kg-budget/summary-shift.json), [`comparisons-shift.json`](../../reports/kg/20261110-kg-budget/comparisons-shift.json). KG minus no graph is -0.00148, CI [-0.00385, 0.00074]; there is again no demonstrated benefit. On this cohort its advantage over matched random/lead selections is also inconclusive. The quality gate fails on both cohorts; the shift interval is wholly below the -0.02 margin.

![First-study answer quality versus context reduction](../../reports/kg/20261110-kg-budget/quality-vs-reduction.png)

Error bars are paired 95% patient-bootstrap intervals for F1 change. The red line is the -2-point quality margin; the dotted vertical line marks 30% context reduction. This is the first failed study, not a successful preservation claim.

The failure is retained. The next study uses a new 400-patient development set and **1,920 separate confirmation patients**, all excluded from the earlier development/test/shift sets. It tests conservative/query-dependent budgets and continuation blocks without adding a trained sentence selector. Its candidates and decision rule are fixed in [`kg-refinement-plan.md`](../../docs/kg-refinement-plan.md), with exact splits in [`kg_refine.lock.json`](../../data/kg_refine.lock.json). The old test cannot select the revised policy, and the new confirmation patients cannot be used for tuning.

A [note-text audit](../../reports/kg/20261110-kg-refine-v1/note-disjointness-audit.json) also found zero whitespace-normalized note overlap between any pair of the five development/test/shift/refinement cohorts, not merely distinct IDs. No content or answer filtering was used to construct the new splits.

The controls are full notes, adapted original legacy, Ishaan's saved PubMedBERT threshold-0.5 selections, the frozen improved KG method, no graph, and token-matched random/lead selections. The adapted legacy control retains its original two-pass prompts and concept-intersection policy, but uses greedy decoding and the shared prose adapter. It is a component comparison under one reader, not a reproduction of the whole original app.

The PubMedBERT replay also has a selector-input difference: upstream passed the benchmark task label and constructed `Task: {task}. {question}` as its query. Our selector does not receive that label. See the pinned [selector source](https://github.com/Ishaank1805/hospital-ai-model-gateway/blob/12c11da9b9164e9f03c99414c3135b0f1e4192d5/ported/ishaan_fb933ed/selector_model.py#L93) and [menu runner](https://github.com/Ishaank1805/hospital-ai-model-gateway/blob/12c11da9b9164e9f03c99414c3135b0f1e4192d5/scripts/menu_run.py#L186). The common reader/prompt makes the resulting context comparison useful, but it is not a controlled comparison with identical selector information or training. This caveat does not erase PubMedBERT's observed compression advantage.

The additional **exploratory question-only control** is complete, using the same reader/prompts and the empty-evidence placeholder. Test F1 is **0.3359**, difference from full -0.1786, CI [-0.1945, -0.1635]. Shift F1 is **0.3504**, difference -0.1556, CI [-0.1749, -0.1358]. All 1,400 raw scores were checked against the saved references. Record context helps substantially under this fixed prompt, but some score comes from prior knowledge or facts already in the question. This is not a pure closed-book capability test and does not establish zero patient disclosure. Sources: [`question-only-summary-test.json`](../../reports/kg/20261110-kg-budget/question-only-summary-test.json), [`question-only-summary-shift.json`](../../reports/kg/20261110-kg-budget/question-only-summary-shift.json).

Primary measures are SQuAD token F1 and context reduction measured with the pinned Qwen2.5-3B tokenizer. Secondary measures are Ishaan's legacy precision/recall/F1, lexical entity recall, ROUGE-1/L, severe degradation rate, empty contexts, budget overflows, parser failures and timing. Entity recall is a lexical proxy, not clinical entity extraction. A severe degradation is an F1 loss greater than 0.25 against that patient's full-note answer.

The predeclared quality target is a lower paired 95% confidence bound for KG-minus-full F1 above -0.02, alongside at least 30% mean context reduction. Intervals use 2,000 patient bootstrap resamples stratified by question type, seed 20261110. Graph-versus-no-graph and matched-baseline results are reported whether favorable or not. No unseen-cohort result will be used to retune this frozen method.

## Independent refinement and explicit protocol amendment

All variants below use the **same 400 development patients**, full-note F1 0.5011. Reused prompts are not new observations. The first six-policy run and the repetition/coverage amendment are retained separately, including source snapshots and cache provenance.

| Development candidate | SQuAD F1 | Context removed | F1 change versus full, 95% CI |
|---|---:|---:|---:|
| Uniform 0.65 | 0.4808 | 36.6% | -0.0202 [-0.0334, -0.0068] |
| Uniform 0.70 | 0.4873 | 31.7% | -0.0138 [-0.0273, -0.0002] |
| Intent 0.85 | 0.4775 | 33.8% | -0.0236 [-0.0366, -0.0098] |
| Intent 0.90 | 0.4789 | 33.3% | -0.0222 [-0.0357, -0.0080] |
| Blocks 0.70 | 0.4871 | 31.8% | -0.0140 [-0.0264, -0.0010] |
| Intent 0.90 + blocks | 0.4818 | 33.4% | -0.0193 [-0.0317, -0.0057] |
| Diversity 0.70 | 0.4852 | 31.6% | -0.0159 [-0.0291, -0.0025] |
| Coverage 0.70 | 0.4853 | 31.6% | -0.0158 [-0.0287, -0.0028] |
| Coverage 0.70 + blocks | 0.4887 | 31.6% | -0.0124 [-0.0251, -0.0001] |

Sources: [`six-policy development`](../../reports/kg/20261110-kg-refine-v1/summary-development.json), [`diversification development`](../../reports/kg/20261110-kg-refine-diversity/summary-development.json). **No candidate passed the original development confidence-bound gate.** Both runs have `selection-failed.json`; those failures have not been overwritten or reclassified.

The best mean result, `coverage70_blocks`, keeps the fixed graph score but adds a 0.25 bonus for uncovered question words and a 0.25 soft repetition penalty, plus whole adjacent continuation blocks. Explicit numeric, polarity, laterality and listed temporal distinctions disable the repetition penalty. This is a ranking heuristic, not a claim of clinical equivalence or lossless evidence retention.

An explicit **post-development promotion-rule amendment**, recorded before any confirmation predictions, nominates the highest mean-F1 candidate with mean loss at most 0.02 and reduction at least 30%, rather than repeatedly searching these 400 notes until a confidence bound crosses the threshold. This nominates `coverage70_blocks` as **unqualified pending independent confirmation**. It does not make the failed development gate pass. The separate [`confirmation frozen record`](../../reports/kg/20261110-kg-confirmation/frozen.json) records that status, the rule, source hashes and development result.

The decisive confirmation used **all 1,920 locked notes**, unchanged models/prompts/metrics, a lower paired **95%** F1-difference bound above **-0.02**, and at least **30%** mean reduction. No final threshold was relaxed. There was no optional stopping or confirmation-based policy change. The amendment and all prior candidates are documented in [`kg-refinement-plan.md`](../../docs/kg-refinement-plan.md). Ada job 67480 completed successfully; the statistical gate failed.

| Confirmation condition | SQuAD F1 | Context removed | F1 change versus full, 95% CI |
|---|---:|---:|---:|
| Full note | 0.5127 | 0.0% | 0 |
| PubMedBERT 0.5 | 0.4737 | 73.2% | -0.0391 [-0.0464, -0.0318] |
| Previous KG 0.65 | 0.4831 | 36.6% | -0.0297 [-0.0359, -0.0234] |
| Coverage 0.70 + blocks | 0.4892 | 31.7% | -0.0235 [-0.0295, -0.0173] |
| No graph | 0.4881 | 31.7% | -0.0247 [-0.0307, -0.0184] |
| Random matched | 0.4737 | 31.9% | -0.0390 [-0.0460, -0.0323] |
| Lead matched | 0.4712 | 31.7% | -0.0416 [-0.0486, -0.0347] |

Sources: [`confirmation summary`](../../reports/kg/20261110-kg-confirmation/summary-confirmation.json), [`paired comparisons`](../../reports/kg/20261110-kg-confirmation/comparisons-confirmation.json). The lower bound -0.0295 fails the -0.02 preservation requirement. The interval overlaps the margin, so this is failure to establish non-inferiority, not proof that the true loss exceeds two points. Severe degradation occurs in 5.0% of refined-policy cases. Refined KG minus no graph is +0.00112, CI [-0.00059, 0.00295]; graph benefit remains inconclusive. All 13,440 raw primary scores and four legacy metrics were independently recomputed, and every summary field reproduced within 1e-12; see [`local audit`](../../reports/kg/20261110-kg-confirmation/local-audit.json). Raw ROUGE was not recomputed in that isolated environment.

![Independent confirmation quality versus context reduction](../../reports/kg/20261110-kg-confirmation/quality-vs-reduction.png)

### What this does and does not test

The frozen selector embeds each entire sentence with SapBERT, then interprets its nearest CUIs as sentence concepts. SapBERT was trained for biomedical entity-name alignment. The 100-name index check below validates the encoder/index pairing; it does **not** validate multi-concept sentence grounding. Therefore the negative results apply to this implemented approximation. They do not isolate whether a graph with correctly linked clinical mentions would help. The next prototype extracts mention spans, links each separately, preserves context attributes, and audits grounding before another QA study.

The separate [mention-grounding audit](../../reports/kg/mention-grounding-v1/README.md) is complete on 50 development sentences with 105 partial assistant-written targets. NER-only extraction exactly matches 92/105 target boundaries. On the 65 targets with exact supplied-vocabulary aliases, the sentence's NER top-one candidate union contains an acceptable CUI for 54/65, versus 5/65 for whole-sentence top-20 retrieval; average candidate sets are 5.44 versus 20 CUIs. Exact-boundary plus top-one linking recovers 53/65. These are vocabulary-conditioned silver checks with ambiguous aliases, not independent clinical linking accuracy. They support investigating mention grounding; no new QA-preservation or compaction result is claimed. The frozen historical selectors remain unchanged.

## Verified implementation checks

Forty local checks pass, covering the original source/schema/graph/budget behavior, numeric observation preservation, note/ID disjointness, continuation and repetition rules, per-run candidate menus, complete-cohort guards, both failed-gate and successful-freeze branches, policy tampering, exact prompt reuse and explicit unqualified nomination. The separate mention tests additionally cover source offsets, context/action scope, original-sentence matching and audit denominators. They do not establish clinical accuracy or independent non-inferiority.

Real-model extraction smoke checks passed for both extractors. The reader passed the fixed-prompt medication and dose smoke checks. An earlier ad-hoc dose question produced an incorrect answer and is retained in the logs; smoke checks are not clinical validation.

The supplied CUI index was checked against both SapBERT output representations. On 100 independently sampled vocabulary concepts, pooled vectors recovered the same CUI in the top ten for 97, while CLS recovered none. The pooled representation is therefore retained for this particular index. This is an artifact-alignment check, not a clinical retrieval score. Raw evidence: [`embedding-integrity.json`](../../reports/kg/embedding-integrity.json); source discussion: [`kg-embedding-alignment.md`](../../docs/literature/kg-embedding-alignment.md).

The historical whole-sentence study used Ada node **gnode074, RTX 2080 Ti**, PyTorch 2.11.0+cu126 and Transformers 5.5.4. The new mention-system reader/confirmation runs use RTX2080Ti ongnode070. No RTX4090, Blackwell or cloud inference is used. Earlier1080 diagnostic/partial-run provenance is retained separately; all future GPU tasks now enforce2080Ti only. [`requirements-kg.lock`](../../requirements-kg.lock) captures the exact75-package GPU environment. Package freezes and session manifests accompany the runs.

The [repeatability check](../../reports/kg/20261110-kg-budget/repeatability.json) matched 60/64 outputs exactly, mean between-output F1 0.9888. Greedy decoding is not bitwise invariant to batch composition. Both real CLI fixtures passed source fidelity, medication/cessation retention and exact requested-category span checks. Structured input retained 26/159 tokens; prose retained 30/131. Their fresh-process wall times were 21.6 and 22.7 seconds with cached model files, including resource loading, not steady-state serving latency. See [`cli-smoke-timings.json`](../../reports/kg/20261110-kg-budget/cli-smoke-timings.json). These two synthetic fixtures do not establish broad-request accuracy generally.

## Reproduce

See [`kg_selector/README.md`](../../kg_selector/README.md) for setup and [`docs/kg-evaluation-plan.md`](../../docs/kg-evaluation-plan.md) for the full protocol, including the recorded development revisions. Large model weights and the trusted user-supplied `.pkl` files are not bundled. Their expected hashes are in [`kg_selector/artifacts.json`](../../kg_selector/artifacts.json).

Within an Ada GPU allocation, after setup:

```bash
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
.venv/bin/python -m kg_selector \
  --note clinical-note.txt --question 'Why was metformin stopped?' \
  --artifacts artifacts --extractor qwen25 --fraction 0.65 --output selection.json
```

Replace `--note clinical-note.txt` with `--emr patient101.json` for structured input. Its offsets refer to the canonical typed-section projection, not the serialized JSON. Existing output files are never overwritten.

CPU checks:

```bash
uv run --python 3.12 --with numpy --with pytest pytest -q tests/test_kg.py
```

The staged runner is `scripts/kg_eval.py`; `scripts/kg_final.slurm` applies the frozen policy to both held-out cohorts, then runs the repeatability and CLI checks. To replay the published frozen policy in a new output directory on Ada:

```bash
.venv/bin/python scripts/kg_eval.py init --run reports/kg/reproduction
cp -n reports/kg/20261110-kg-budget/frozen.json reports/kg/reproduction/frozen.json
sbatch scripts/kg_final.slurm reports/kg/reproduction
```

To repeat model/budget selection instead, run `scripts/kg_dev.slurm` on a fresh initialized directory before submitting the final script. Each replay needs its own output directory; existing contexts and reports are never overwritten. Resuming a partially completed run uses the individual stages rather than restarting the whole shell script.

## Limits

This is one English-language synthetic-note dataset family, notes of 100–4,000 characters, and one answer model. Long longitudinal EHRs are not benchmarked. Reference answers and clinical evidence labels have not been clinician-validated. Token F1 does not establish medical safety or correct reasoning. Public-data contamination in pretrained models is not excluded. Context reduction measures disclosure volume, not residual identifier leakage. There is no frontend, gateway routing, redaction benchmark, dialogue compaction or real-hospital deployment in this experiment.

# Mention-based EMR context compaction — results

The frozen `conservative65` policy **passed the predeclared aggregate target** on **2,000 previously unused synthetic clinical records**.

| Measure | Observed result | Predeclared requirement |
|---|---:|---|
| Mean context removed | **30.26%** | At least 30% |
| Mean context retained | 69.74% | — |
| QA token F1: full → selected | 0.5138 → 0.5004 | Evaluate with the same reader |
| Mean F1 loss | **1.34 points** | — |
| Paired 95% interval for F1 loss | **0.87–1.83 points** | Upper bound below 2 points |

F1 scores use the 0–1 scale; an **F1 point** means 0.01 on that scale. Context removal is the mean of each record's removed-token fraction, not a fraction of the combined corpus. The measured quality loss is detectable; passing the allowed-loss criterion does not mean quality was unchanged.

**Scope of the result.** Patient-fact questions lose 2.36 points, and not every subgroup meets both targets. A simpler CUI-free control performs similarly overall. This is a reproducible benchmark result for the complete system. Clinical safety, preservation for every question type, and a clear advantage for the graph machinery remain unestablished.

## Independent confirmation

The selected policy is `conservative65`, frozen before confirmation in [frozen.json](reports/kg/20261110-mention-v3/frozen.json). All six methods use the same pinned Qwen2.5-3B-Instruct reader, original Ishaan prompts and metrics, greedy FP16/SDPA decoding, batch size 8 and 100 new-token limit. Answers were generated on an Ada RTX 2080 Ti. No source, budget or decision threshold was retuned on these records.

| Condition | SQuAD F1 | Context removed | F1 change versus full, points [95% CI] | Severe loss |
|---|---:|---:|---:|---:|
| Full note | 0.5138 | 0.00% | Reference | 0.00% |
| **Mention + graph (selected)** | **0.5004** | **30.26%** | **-1.34 [-1.83, -0.87]** | **2.95%** |
| No graph | 0.4983 | 30.28% | -1.54 [-2.03, -1.07] | 2.95% |
| CUI-free lexical / section | 0.4997 | 30.31% | -1.41 [-1.89, -0.91] | 2.80% |
| Random matched | 0.4727 | 30.45% | -4.10 [-4.74, -3.42] | 8.85% |
| Lead matched | 0.4686 | 30.42% | -4.52 [-5.19, -3.83] | 8.35% |

Sources: [complete summary](reports/kg/20261110-mention-v3/summary-confirmation.json), [verdict](reports/kg/20261110-mention-v3/verdict.json), [raw predictions](reports/kg/20261110-mention-v3/answers-confirmation.jsonl). Severe loss means an individual F1 decrease greater than 0.25; it occurred in **59/2,000 selected-policy cases**. The selector retained the full source in **307/2,000 cases (15.35%)**, with no recorded budget overflows. The 65% ordinary budget is overridden conservatively for those requests, so measured overall retention is 69.74%.

![Independent confirmation and matched controls](reports/kg/20261110-mention-v3/confirmation-quality.png)

The final rule was fixed before inference: **at least 30% mean reduction and a lower paired 95% F1-difference bound above −0.02**. Bootstrap uses 2,000 resamples stratified by question type and ID band, seed 20261110. The observed lower bound is **−0.0182931**. The reduction target is passed narrowly, by 0.26 percentage points; larger savings are not claimed.

## What the ablations show

The selected system beats token-matched random by **2.77 F1 points**, CI **[2.10, 3.41]**, and lead by **3.18 points**, CI **[2.50, 3.90]**. Selection therefore matters at this retained context size.

Removing the graph from this hybrid lowers F1 by **0.21 points**, CI **[0.05, 0.35]**. This is a small exploratory paired effect. Against the **CUI-free lexical/section control**, the gain is only **0.07 points**, CI **[−0.28, 0.41]**, so the extra grounding/graph complexity has no demonstrated advantage over that simpler control. These comparisons are exploratory and have no multiple-comparison adjustment. The CUI-free control also passes the aggregate preservation target; it was not selected post hoc as a replacement method. It removes CUI/graph scores and concept-coverage rewards while retaining scope/fallback rules, adjacency, lexical coverage and repetition terms; applicable literal and section bonuses remain.

Source: [paired comparisons recomputed from predictions](reports/kg/20261110-mention-v3/independent-audit-confirmation.json).

## Comparison with Ishaan's selector

The available paired comparison is a replay of Ishaan's archived **PubMedBERT selector at threshold 0.5** on the same **400 development records**, with both sets of answers generated using the common reader. This is a different comparison from the independent 2,000-record result above.

| Shared development condition | Context removed | QA F1 | F1 loss versus its full-note control |
|---|---:|---:|---:|
| Full note | 0.00% | 0.5016 | Reference |
| Our selected method | 31.03% | 0.4968 | 0.48 points |
| Ishaan's selector, replayed | 73.70% | 0.4702 | 3.14 points |

**Ishaan's selector compresses substantially more.** Our method retains more context and has a smaller observed QA loss on this shared sample. The comparison does not establish overall superiority: our policy was selected on these development records, the compression levels differ, and the upstream selector also received the benchmark task label.

There is no paired PubMedBERT result on our fresh 2,000-record confirmation cohort; its archived contexts do not cover those records. Source: [development summary](reports/kg/20261110-mention-v3/summary-development.json), [replay provenance](data/menu_pubmedbert_contexts.provenance.json).

## Subgroups and secondary measures

These breakdowns were prespecified as descriptive, not separate qualification gates.

| Question type | n | Full F1 | Selected F1 | Context removed | F1 change, points [95% CI] |
|---|---:|---:|---:|---:|---:|
| Patient facts | 500 | 0.5473 | 0.5237 | 35.77% | -2.36 [-3.39, -1.37] |
| Relations | 500 | 0.5106 | 0.4987 | 35.64% | -1.19 [-2.07, -0.32] |
| Terminology | 500 | 0.4278 | 0.4193 | 13.90% | -0.85 [-1.67, -0.08] |
| Timelines | 500 | 0.5695 | 0.5599 | 35.75% | -0.95 [-2.05, +0.13] |

Patient-fact preservation is not established under the 2-point margin. Relations and timelines also have intervals crossing that margin. The main ID band removes **30.61%** with delta **−1.44 points**, CI **[−2.08, −0.83]**; the shift band removes **29.91%** with delta **−1.23**, CI **[−1.96, −0.56]**. Thus neither band independently clears both gates. An ID-band shift is not a new-hospital validation.

| Secondary measure | Full note | Selected |
|---|---:|---:|
| Legacy precision | 0.5973 | 0.5938 |
| Legacy recall | 0.4104 | 0.3984 |
| Legacy F1 | 0.4559 | 0.4457 |
| Lexical entity-recall proxy | 0.5100 | 0.4948 |
| ROUGE-1 | 0.5410 | 0.5276 |
| ROUGE-L | 0.4589 | 0.4471 |

The entity measure above is Ishaan's lexical keyword proxy, not clinical entity-linking recall. Token F1 and ROUGE can change with answer wording as well as factual omissions. No clinician-adjudicated answer score is claimed.

## The implemented system

The standalone backend receives a question and either a prose note or the original legacy structured EMR. It returns original source text and offsets. It uses no trained evidence-selector checkpoint, does not summarize a conversation and leaves the frontend unchanged.

1. **Find mention candidates.** CPU scispaCy broad and BC5CDR models plus the supplied vocabulary retain mention offsets, abbreviations, overlapping candidates and rule-based medspaCy context. Negation, uncertainty, history, family cues, literal times and conservative medication-action candidates remain separate. Structured records also preserve raw dose/status/start/end/stop fields.
2. **Ground names, not whole sentences.** The pinned SapBERT/index pair supplies the top three name candidates above cosine 0.75, supplemented by exact vocabulary alternatives. These are retrieval weights, not calibrated probabilities or asserted patient diagnoses. Prose sentences carry concept sets; structured input uses complete original typed records, including multi-sentence fields.
3. **Rank evidence.** The score combines direct concept matching (0.45), lexical matching (0.35) and one-hop diagnostic-relation graph matches (0.20), with literal anchors, requested-section scores, adjacency and coverage terms. Graph expansion discounts by 0.65 and caps at 32 neighbors per seed in CUI order. The allowed relations are restricted; this is not general clinical reasoning.
4. **Respect query scope.** Broad abbreviation-list questions retain the full note. Specific abbreviation questions retain surrounding context at the original 65% budget and fall back if the literal is missing. Other questions use the section/literal/graph selector at 65%. All 11 original record categories and full-record requests are supported; unreliable unstructured headings trigger a full-record fallback. The standard mention/section path preserves whitespace between adjacent selected sentences. The specific-abbreviation path retains the legacy newline join, so inter-sentence whitespace may change. Neither path cuts a selected sentence or typed record mid-value.

[Code and CLI](kg_selector/MENTION_README.md) · [selection implementation](kg_selector/mention_selection.py) · [protocol and amendments](docs/kg-mention-plan.md) · [model revisions](kg_selector/models.json) · [artifact hashes](kg_selector/artifacts.json).

## Comparable data and evaluation integrity

The source is [Asclepius synthetic clinical notes](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes/tree/52af6897eb1bf275a8937ae54bf42da381fe9421), matching the source and four task categories in Ishaan's pinned disclosure-menu work at `12c11da9b9164e9f03c99414c3135b0f1e4192d5`. The new confirmation contains 250 records per question-type × ID-band cell: 2,000 total, with no answer-alignment filter and note lengths 100–4,000 characters.

All **12,000 previously used IDs** were excluded; exact whitespace-normalized notes were deduplicated against prior menu data and within confirmation. Source article identities are unavailable, so related paraphrases and pretraining contamination cannot be ruled out. [The cohort lock](data/kg_mention.lock.json) records source revision, CSV/file digests, sampling salt and exclusions. Dataset attribution and redistribution terms are in [data/README.md](data/README.md).

Development reused the same 400 records. The first mention menu and the abbreviation-only revision both failed; neither was promoted. The third revision qualified at **31.03% reduction**, delta **−0.48 points**, CI **[−1.47, 0.52]**. Exact same-stack development answer reuse is logged and never treated as new observations. Confirmation answers were generated fresh. All failed variants and posthoc development diagnostics are retained in [the development trajectory](reports/kg/MENTION_STUDY.md) and [iteration ledger](autoresearch/classic-261110-0940/classic-results.tsv).

The earlier whole-sentence SapBERT studies failed their independent quality gates. Those full results, the Qwen2.5/Qwen3.5 comparison and controls are preserved in [the historical report](reports/kg/WHOLE_SENTENCE_RESULTS.md). They have not been relabelled as successful.

## Grounding remains approximate

The initial 50-sentence assistant-labelled pilot suggested much better concept recovery from mention names than from whole sentences, but its labels were partial and vocabulary-conditioned. The independent [MedMentions](https://github.com/chanzuckerberg/MedMentions/tree/14578232bb6cdf290fea9dd7fee60a3e01ee6fd5) check supplied expert-annotated oracle spans from biomedical abstracts, not EMRs.

Of 1,000 sampled official-test mentions, **565** have a gold CUI in the supplied index. Conditional name-retrieval recall is **62.3% at one candidate, 75.0% at three and 78.6% at five**; unconditional values are **35.2%, 42.4%, 44.4%**. This exposes coverage and disambiguation limits. It is not an end-to-end clinical NER/linker score and was not used to tune the QA policy. [Raw oracle predictions and summary](reports/kg/medmentions-oracle-v1/summary.json).

## Verification and reproduction

The remote reproducibility audit recomputed **12,000 predictions, 84,000 metric values, 6,000 selector source-span checks**, every tokenizer count and every summary field. It verified the cohort lock and unchanged reader stack and recovered the same verdict. A separate local process matched it exactly, with zero summary error. **Both passes use the evaluator's shared scoring/bootstrap implementation**: they detect corrupted inputs, incomplete outputs and inconsistent summaries, but cannot rule out a bug shared by that implementation. [Remote audit](reports/kg/20261110-mention-v3/independent-audit-confirmation.json), [local repeat](reports/kg/20261110-mention-v3/local-repeat-audit-confirmation.json).

The final result is for the recorded prompt order and batch size. Final-run sensitivity to changing batch composition or order was not measured. Development-cache checks pin the reader software, model and GPU family but do not identify the complete CUDA/driver environment; the actual run's package and hardware records are retained for reproduction.

**91 regression tests pass**, with eight upstream warnings. Five real-model CLI cases passed: both input formats, pure medication requests, repeated dated lab observations and negative evidence. [CLI checks](reports/kg/20261110-mention-v3/mention-cli-checks.json). Cold process times were **61–67 seconds**, including repeated NLP/index loads; no serving-latency speedup is claimed.

All final QA uses **Ada RTX 2080 Ti, gnode070**, driver 595.91.07; job 68136 completed in **1:37:05**. The current launchers enforce **2080 Ti only**, including a pre-CUDA check, and never probe the laptop GPU without SLURM. An earlier partial 1080 run was discarded for throughput before the stricter instruction; its history remains. No 4090 or Blackwell work was performed.

```bash
# In an Ada RTX 2080 Ti allocation, from the repository root:
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
.venv/bin/python scripts/kg_mention_cli.py \
  --cpu-python .venv-mentions/bin/python \
  --note clinical-note.txt --question 'Why was metformin stopped?' \
  --artifacts artifacts --policy conservative65 --output selection.json
```

Use `--emr patient.json` for structured input. Send only `selection["context"]` to the reader. Selected annotations and raw record attributes are diagnostics, and offsets refer to the original note or canonical structured projection. Outputs refuse to overwrite existing files.

The CPU and GPU environments are separately pinned in [requirements-mentions.lock](requirements-mentions.lock) and [requirements-kg.lock](requirements-kg.lock). Setup, staged re-evaluation and audit commands are in [the backend guide](kg_selector/MENTION_README.md). Reproductions use new output directories; no saved results are overwritten. Source fidelity establishes exact returned text, not clinical completeness or safe omission of every other record. Retrieval is not de-identification, and the absolute QA accuracy of this small reader remains limited.

## Pre-push review and code version

[The review record](reports/kg/review/REVIEW.md) separates the two completed subagent reviews from the parent delivery checks and records fixes, evidence and remaining limits. The third subagent could not complete because of a provider usage limit.

The numerical benchmark belongs to the frozen source snapshots and the original result checkpoint `f4893bb`. The reviewed code adds central artifact verification, an exact 2080 Ti guard, contracted-negation metadata support, additional structured date fields and fuller CLI provenance. Selection/scoring code and reader/encoder computation functions are unchanged. All 6,000 selected/no-graph/CUI-free contexts match the saved outputs using cached features, and 102 CPU tests pass. These checks are not a new NER, embedding or answer-generation evaluation of the post-review version.

For a portable algorithm replay, use the publication-normalized source snapshots with the recorded trusted artifacts and environments; byte-exact original execution records remain in the private local archive. For a new run of the reviewed code, initialize a fresh output directory; do not replace a published frozen manifest to bypass the source-change guard. Original results, source snapshots and the original report digest remain preserved. The reviewed report has its own [release integrity record](reports/kg/review/review-release-check.json).

## Publication naming

This publication copy uses neutral names for internal paths and historical controls. [PUBLICATION.md](PUBLICATION.md) explains the normalization and digest mapping. Numerical and clinical payloads are unchanged; original execution bytes are retained locally.

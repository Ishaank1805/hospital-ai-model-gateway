# Mention-based clinical context compaction

Independent confirmation is complete. **The aggregate criterion passed:** 30.26% context removal, F1 0.5004 versus 0.5138 for full notes, with an F1 difference of −0.01337 (95% CI [−0.01829, −0.00866]). All 2,000 records and six methods are complete. Remote and local reproducibility audits agree; both use the same scoring implementation. [The final report](../../RESULTS.md) leads with this result and its limits: patient-fact questions lose 2.36 points and the CUI-free baseline is statistically similar. The development trajectory below is retained separately.

## Frozen system

`conservative65` is frozen in [the run record](20261110-mention-v3/frozen.json). It uses CPU clinical mention detection/context rules, per-mention SapBERT candidates, weighted sentence concept sets, one-hop SNOMED query expansion, lexical anchors and requested-record sections. It has no trained clinical evidence-selector checkpoint and no generative query-extraction step. The frontend is unchanged.

The query/record concepts are retrieval alternatives, not asserted patient diagnoses. Negated, historical, uncertain and family mentions remain evidence. The source text, dates, units and qualifiers are returned unchanged within selected spans.

Scope matters: broad abbreviation-list requests return the full record; narrow abbreviation questions retain surrounding clinical context under the original 65% ranking budget and fall back when the literal is not retained. Other requests use the mention/literal/section score at 65%. Explicit broad categories preserve requested sections; missing reliable headings conservatively retain the record. Structured input carries exact original record boundaries and raw status/dose/date fields, protecting nested headings and multi-sentence fields. Prose units remain clinical sentences. Full-record requests return the full record.

Method/protocol: [implementation](../../kg_selector/mention_selection.py), [CLI and environments](../../kg_selector/MENTION_README.md), [recorded development revisions](../../docs/kg-mention-plan.md). Pass only the output's `context` field to the downstream reader; selected annotations and provenance are diagnostics.

## Development trajectory

Every row uses the same 400 development records, full-note F1 **0.501617** and the same pinned Qwen2.5-3B reader stack. Exact same-stack prompt reuse is recorded; reused answers are not new observations. The first two menus failed and were preserved.

| Revision / policy | F1 | Context removed | F1 difference, 0–1 scale [95% CI] | Gate |
|---|---:|---:|---:|---|
| v1 mention65 | 0.4870 | 35.8% | -0.0146 [-0.0267, -0.0017] | Failed |
| v1 mention70 | 0.4835 | 30.8% | -0.0181 [-0.0314, -0.0047] | Failed |
| v1 adaptive90 | 0.4824 | 32.4% | -0.0192 [-0.0334, -0.0052] | Failed |
| v1 adaptive95 | 0.4880 | 32.9% | -0.0136 [-0.0280, 0.0023] | Failed |
| v2 literal65 | 0.4777 | 43.6% | -0.0239 [-0.0361, -0.0114] | Failed |
| v2 focus65 | 0.4789 | 43.6% | -0.0227 [-0.0345, -0.0103] | Failed |
| v2 focus95 | 0.4806 | 30.2% | -0.0210 [-0.0320, -0.0090] | Failed |
| **v3 conservative65** | **0.4968** | **31.0%** | **-0.0048 [-0.0147, 0.0052]** | **Passed development** |
| v3 conservative63 | 0.4892 | 32.6% | -0.0124 [-0.0229, -0.0020] | Failed |
| v3 conservative60 | 0.4856 | 35.0% | -0.0160 [-0.0273, -0.0046] | Failed |

Sources: [v1](20261110-mention-v1-2080/summary-development.json), [v2](20261110-mention-v2/summary-development.json), [v3](20261110-mention-v3/summary-development.json). The original failed whole-sentence studies remain in the [historical report](WHOLE_SENTENCE_RESULTS.md) and their run directories.

The v2 failure showed that retaining acronym-bearing sentences alone did not preserve the small reader's utility. The source can require surrounding context for disambiguation, and answer wording also affects token-overlap F1. This was corrected on development; the confidence margin was not relaxed. Posthoc development recombinations were diagnostic only, followed by an actual evaluated implementation.

The v3 independent development audit checked all 2,000 patient-method predictions, 14,000 metric values, 1,200 selector source spans, all token counts and every summary field exactly. See [the audit](20261110-mention-v3/independent-audit-development.json). The 86 regression checks covered both old behavior and new scope/schema/gating cases; hardware-policy tests were added separately afterward.

## Independent confirmation protocol

The new 2,000-record cohort is balanced across four question types and two ID bands, 250 per cell. It excludes 12,000 previously used patient IDs and exact whitespace-normalized prior menu notes. Source revision, full CSV digest, sampling salt and selected-file digest are in [the cohort lock](../../data/kg_mention.lock.json). There is no answer-alignment selection filter. Source article-family separation is unavailable, so related paraphrases cannot be ruled out.

The six conditions are full note, frozen method, no graph, CUI-free lexical/section control, token-matched random and token-matched lead. They share the pinned Qwen2.5-3B reader, original prompts, greedy FP16/SDPA, batch size 8 and a 100-token cap. The tokenizer measures actual context tokens. Stratified patient bootstrap uses 2,000 resamples, seed 20261110 and band×question type strata. All subgroups and failures are reported in the final report. There is no optional stopping or confirmation-based tuning.

No fresh-cohort PubMedBERT result is claimed: its archived contexts cover the earlier menu cohort. On the overlapping 400 development records, its replay has F1 0.470231 at 73.7% reduction; that upstream selector also received the benchmark task label, unlike this method. This is a compression/quality trade-off, not evidence that our method dominates it.

## Independent concept-name diagnostic

The [MedMentions official dataset](https://github.com/chanzuckerberg/MedMentions/tree/14578232bb6cdf290fea9dd7fee60a3e01ee6fd5) provides externally annotated UMLS concepts. A deterministic sample of 1,000 official-test mentions was selected without vocabulary filtering. Gold spans were supplied, so this checks name-to-CUI retrieval, not NER or contextual linking, and the texts are biomedical abstracts rather than EMRs.

| Denominator | n | Recall@1 | Recall@3 | Recall@5 |
|---|---:|---:|---:|---:|
| All sampled mentions | 1,000 | 35.2% | 42.4% | 44.4% |
| Gold CUI exists in supplied index | 565 | 62.3% | 75.0% | 78.6% |

Source: [raw predictions and summary](medmentions-oracle-v1/summary.json). Counts were independently recomputed from all 1,000 predictions. The result exposes both index-coverage and ambiguity limits; it does not validate hard clinical entity assignments. These labels were not used to tune the compaction threshold or policy. The earlier 50-sentence assistant-labelled audit remains a separate, weaker diagnostic.

## Hardware and limits

All completed reader comparisons and the final confirmation used Ada RTX 2080 Ti. An earlier GTX 1080 Ti FP16 attempt was cancelled for throughput and never supplied a quality conclusion; its partial outputs are excluded. Following the user's stricter instruction, all live launchers now enforce **RTX 2080 Ti only** before CUDA and refuse any other family. The laptop GPU remains suspended. The final job's guard check records RTX 2080 Ti driver 595.91.07.

This is a research evaluation with one reader and synthetic notes. Exact text/source-offset checks do not establish clinical completeness or correct entity linking. Token F1 includes wording effects, and rare severe losses must be considered separately from the mean. Retrieval is not de-identification. Cold CLI process times include repeated NLP/index loads and are not serving-latency measurements.

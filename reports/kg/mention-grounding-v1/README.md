# Mention grounding prototype

This is a separate representation audit, not another successful compaction result. The frozen whole-sentence selectors and their failed quality gates are unchanged.

## Implementation

1. Run CPU clinical sentence splitting, broad scispaCy NER, BC5CDR disease/chemical NER, abbreviation expansion and exact vocabulary matching. Keep overlapping proposals and source offsets. Broad NER and dictionary matches are candidate generators, not assertions that a mention is clinically meaningful.
2. Run medspaCy ConText over those spans. Keep negation, uncertainty, historical, hypothetical and family flags separately, with cue offsets. A false flag means no rule fired; it does not prove a condition is current, confirmed or belongs to the patient.
3. Record explicit ISO dates and relative time literals without inventing event dates. Medication action candidates require an adjacent action and a chemical/ontology ingredient-role hint. They distinguish reported, negated, proposed and imperative actions; they do not reconstruct the current medication list. Chemical is not synonymous with medication. Complex coordination and chronology remain unresolved.
4. On Ada, encode each mention's surface or explicitly detected abbreviation long form with the pinned SapBERT/index pair. Save top-five CUIs and similarities. Neural candidates remain unresolved because no acceptance threshold has been calibrated. Only a unique exact supplied-vocabulary alias present in the graph is marked as a provisional link; that status does not establish clinical disambiguation.
5. `match_grounded_sentences(document, expanded_concepts)` matches accepted concept sets against a CUI-to-weight map such as the existing `graph_weights` output. It counts each concept once per sentence and returns original text, offsets and matching mention attributes in source order. Negative and uncertain mentions remain evidence. This adapter is unit-tested; it has not been evaluated as an end-to-end compaction policy.

Code: [`mention_grounding.py`](../../../kg_selector/mention_grounding.py), [`kg_mentions.py`](../../../scripts/kg_mentions.py), [`kg_grounding_audit.py`](../../../scripts/kg_grounding_audit.py). The original bytes used by the extraction/linking probe are under [`source/`](source/); the sentence-matching adapter and a regression fix for negated instructions such as `Do not stop aspirin` were added afterward. They do not change the recorded span/CUI recovery metrics; those probe predictions remain frozen.

The [scispaCy documentation](https://allenai.github.io/scispacy/) describes broad mention detection and the BC5CDR disease/chemical model. [medspaCy](https://github.com/medspacy/medspacy) supplies clinical sentence splitting and rule-based context. The supplied vocabulary has no semantic-type table; ingredient-role graph edges are only a medication hint.

## Audit protocol and limits

The input is 50 documents from the existing **development** cohort, not the confirmation cohort: 13 patient-fact, 13 relation, 12 terminology and 12 timeline notes. Within each type, notes were sorted by SHA256(`mention-probe-v1:` + patient ID). A sentence was selected deterministically by SHA256(`mention-sentence-v1:` + sentence text), among sentences 25–350 characters long, with no colon in the first 35 characters and no leading `-` or `[REDACTED]`. These filters do not define a representative clinical population. Full notes are retained for abbreviation and context processing; only the saved audit sentence is linked/scored.

Before inspecting predictions, the assistant wrote **105 partial mention targets** and **13 targeted polarity checks** across those sentences. Seven sentences have no selected target. These are silver checks, not exhaustive or clinician-reviewed annotations. They support targeted recall and error inspection, not precision, clinical safety or generalization claims. The initial incomplete annotation write is preserved as `silver-targets.partial.jsonl`; `silver-targets.spans-only.jsonl` precedes the polarity annotations. Both are superseded by `silver-targets.jsonl`.

CUI checks use the target's exact normalized aliases in the supplied vocabulary, independently of FAISS outputs. Any CUI associated with an ambiguous alias counts as a hit. This is an optimistic vocabulary-conditioned sanity check, not independently adjudicated clinical entity linking. Targets without an exact vocabulary alias stay in the boundary-recall denominator and are excluded from the CUI denominator. NER-only and dictionary-assisted results are separate; dictionary-assisted alias recovery is partly built into the method. Candidate budgets are reported and differ between methods. Whole-sentence retrieval uses top 20 per clinical segment; mention retrieval uses top one or five per mention.

## Reproduce

Use a separate Python 3.10 environment with [`requirements-mentions.lock`](../../../requirements-mentions.lock) for CPU extraction/auditing. Model archives are 0.5.4, spaCy is 3.7.5 and scispaCy code is 0.6.2. The model-declared spaCy range is compatible with 3.7.5; this exact combination was exercised in the tests. The GPU environment remains the original `requirements-kg.lock` environment and does not need spaCy.

```bash
# Run from the repository root; set these paths to the two separate environments.
"$MENTION_PYTHON" scripts/kg_mentions.py extract \
  --input reports/kg/mention-grounding-v1/probe-documents.jsonl \
  --artifacts /path/to/trusted-pickles --output /tmp/extracted.jsonl

# Inside an allowed Ada GPU allocation, using its existing model cache:
.venv/bin/python scripts/kg_mentions.py link \
  --input /tmp/extracted.jsonl --artifacts artifacts --output /tmp/linked.jsonl

# The report command refuses to overwrite audit.json.
"$MENTION_PYTHON" scripts/kg_grounding_audit.py \
  --run reports/kg/mention-grounding-v1 --artifacts /path/to/trusted-pickles
"$MENTION_PYTHON" -m pytest tests/test_kg*.py -q
```

The actual linking job was **67873**, completed in 56 seconds on Ada `gnode020`, **GTX 1080 Ti**, driver 570.211.01. Job 67863 was cancelled while pending because gnode074 had no free GPU; it performed no inference. The replacement job had a pre-CUDA GPU-family allowlist. No 4090, Blackwell or laptop GPU was used. `mentions-67873.log` records the hardware and 416 unique mention / 50 sentence strings. Audit inputs retain exact hashes in `audit.json`.

## Findings

All **40 checks pass**, including the unchanged original/refinement tests, actual CPU models, negation scope, family/uncertainty flags, medication action scope, source offsets, sentence concept-set matching, and audit denominator/dictionary separation. Warnings about Click deprecation and an empty abbreviation matcher were observed; no execution failures remained.

| Partial-target boundary check | NER only | NER plus dictionary |
|---|---:|---:|
| Exact boundaries, all 105 targets | 92/105 (87.6%) | 97/105 (92.4%) |
| Any span overlap, diagnostic only | 105/105 | 105/105 |
| Exact boundaries and targeted polarity correct | 12/13 | 12/13 |

There are 274 NER-derived proposals versus 586 union proposals across the 50 audit sentences, including sentences with no selected target. Overlap recall is easy to inflate with broad spans and is not evidence of precision. The one end-to-end polarity failure is a missing exact span for `spindle tumor cells`; the smaller returned `tumor` and `tumor cells` spans were not negated. All 12 polarity targets with exact returned spans had the expected flag, but this tiny subset is not a general context-accuracy estimate.

Only **65/105 targets** have exact normalized aliases in the supplied vocabulary; **25/65** of those have multiple possible CUIs. The other 40 are unscored for CUI recovery, not necessarily absent from the ontology. Examples include plural forms, multiword procedures, abbreviations and misspellings. The audit does not adjudicate their correct CUIs.

| CUI present anywhere in the sentence's candidate set | Targets recovered, out of 65 | Mean distinct CUIs per audit sentence |
|---|---:|---:|
| Whole-sentence SapBERT, top 20 | 5 (7.7%) | 20.00 |
| NER mentions, top 1 per mention | 54 (83.1%) | 5.44 |
| NER mentions, top 5 per mention | 60 (92.3%) | 27.08 |
| NER plus dictionary, top 1 per mention | 57 (87.7%) | 10.98 |
| NER plus dictionary, top 5 per mention | 63 (96.9%) | 53.20 |

The stricter check requiring the **correct target boundaries and a matching CUI on that exact mention** recovers 53/65 with NER top one and 58/65 with NER top five. Dictionary-assisted values are 57/65 and 63/65. These rows use the raw SapBERT candidates, not the provisional exact-alias `linked_cui` field.

Restricting to the 40 targets with a unique vocabulary CUI, NER top-one union recovers 32/40 versus whole-sentence top-20 at 4/40; the stricter exact-boundary NER value is 31/40. This reduces the ambiguous-alias scoring advantage but retains the same vocabulary-based silver-label limitation. [`alias-strata.json`](alias-strata.json) separates both groups.

The NER top-one comparison recovers far more target CUIs despite a smaller average candidate set. It supports the narrow diagnosis that whole-sentence embedding was a poor concept-grounding interface in these cases. It does not validate clinical disambiguation: aliases define the scoring targets, ambiguous alternatives all count, labels are partial and assistant-written, and the sample is development data. The larger top-five and dictionary unions also spend different candidate budgets.

Observed boundary failures include `isthmic parts` versus `isthmic`, missing the tracer qualifier in `68Ga-PSMA PET/CT scan`, and splitting `palatal defect` or `unclear vision`. The target boundaries themselves are silver judgments. Broad extraction and the large supplied vocabulary also propose ordinary words; precision was not measured. No heuristic was retuned to hide these failures.

**Decision:** keep this as a separate prototype and continue with independently reviewed span/CUI labels, ambiguity handling and a conservative acceptance rule before freezing another QA experiment. New end-to-end evaluation needs unused patients; the 1,920 confirmation patients remain a completed test of the earlier method. This audit has not established context reduction, clinical relevance ranking, broad-question coverage or QA preservation for the mention-based path.

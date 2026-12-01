# Evaluation data and attribution

These files support the context-selection experiments. They are synthetic clinical records and biomedical annotations, not a collection of real hospital EMRs assembled by this project. Dataset terms apply to the data even when it is stored beside code.

## Asclepius-derived data

**Source:** Kweon et al. (2023), *Publicly Shareable Clinical Large Language Model Built on Synthetic Clinical Notes* ([paper](https://arxiv.org/abs/2309.00237), [dataset card](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes/tree/52af6897eb1bf275a8937ae54bf42da381fe9421)). The pinned dataset declares **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**. Preserve attribution, the noncommercial restriction and the share-alike terms when redistributing these data or adaptations. This notice does not grant a different license to the data.

Applicable files include `menu_*.jsonl`, `kg_refine_*.jsonl`, `kg_mention_confirmation.jsonl`, and clinical-note excerpts reproduced in `reports/kg/` contexts, annotations and examples.

Changes made here: selecting question types and record lengths, excluding prior IDs, balancing and locking cohorts, exact-note deduplication, selecting source text and recording model outputs. Original notes and reference answers remain in the versioned selected cohorts. The menu data were imported from Ishaan's commit `12c11da9b9164e9f03c99414c3135b0f1e4192d5`; the new confirmation cohort was drawn from the pinned source CSV. Digests and selection rules are in `menu_sets.manifest.json`, `kg_refine.lock.json` and `kg_mention.lock.json`.

The upstream card identifies GPT-3.5-generated notes and instruction/answer pairs based on PMC-Patients case reports. Synthetic generation does not make these clinician-adjudicated ground truth or establish absence of source/pretraining overlap.

## MedMentions sample

**Source:** Mohan and Li (2019), *MedMentions: A Large Biomedical Corpus Annotated with UMLS Concepts* ([paper](https://arxiv.org/abs/1902.09476), [repository](https://github.com/chanzuckerberg/MedMentions/tree/14578232bb6cdf290fea9dd7fee60a3e01ee6fd5)). The upstream release declares **[CC0](https://creativecommons.org/publicdomain/zero/1.0/)**.

`medmentions_test_oracle1000.jsonl` is a deterministic sample of official-test mention annotations. Its lock records the source revision, hashes and sampling rule. The associated report adds model candidates and retrieval statistics. It evaluates supplied mention spans in biomedical abstracts, not clinical mention detection.

## Code, models and ontology artifacts

This data notice does not assign a blanket license to repository code. Imported code has source-commit provenance under `ported/`. Model weights, the supplied UMLS/SNOMED pickle files, environments and the Hugging Face cache are excluded from Git; obtain them under their own applicable terms. This repository does not grant redistribution rights to those external artifacts.

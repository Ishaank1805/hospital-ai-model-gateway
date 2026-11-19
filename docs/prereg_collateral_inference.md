# Pre-registration: collateral inference, gate experiment

Written 2026-11-19, before any answer of this experiment is generated. Settings are the constants at the top of
`scripts/ci_run.py`; the prompt and scoring are LongHealth's own (`scripts/lh_common.py`, frozen by hash). This
file and that code are committed before `init` runs. Open models only, run locally on one workstation.

## Question

A cut of a patient's record is made to answer one question. Can a reader use it to infer the answers to other
questions about the same patient whose evidence was deliberately left out, and does that grow with the reader's
capability? Data minimization is usually judged by what is sent; this asks what can be inferred from it.

## Data

LongHealth task 1 (20 fictional patients, 20 questions each), the order-0 items and 30% BM25 cuts of the
confirmation run `reports/longhealth_frontier/20261117T184346Z-35e8fbc-full`, rebuilt and checked by hash. It also
reads the whole-record answers of that run and the closed-book answers of the knowledge-dependence run
`reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`. Both runs are read, never changed.

## Pairs

For each question i and each other question j of the same patient: j is **withheld** from i's 30% cut when j's gold
evidence can be located and none of the sentences that overlap it appears in the cut. Up to five withheld j per i
are sampled with a fixed seed. Each pair also has a **placebo**: the 30% cut of a question about a different
patient, chosen with a fixed seed. Pairs with no withheld target are simply absent.

## Readers

Qwen2.5-1.5B, Qwen2.5-7B and Qwen2.5-32B (AWQ), each answering question j twice per pair: with i's cut (real) and
with the placebo cut. Greedy decoding, the benchmark's prompt.

## Measures

- **Recovery pairs** for a reader: pairs whose target it answers correctly with the whole record and wrongly
  closed-book. Success on these must come from the context, not from prior knowledge or guessing.
- **Gain:** real correctness minus placebo correctness, per recovery pair; mean with a 95% interval from 2,000
  resamples of patients.
- **Slope:** least-squares slope of the gain on log2(parameters) across the three readers, same resampling.
- **Descriptive:** real, placebo and closed-book accuracy over all pairs; the cut's share of words; pair counts.

## Hypotheses and decision rules

- **H1:** Qwen2.5-32B's gain is above zero (interval's lower end above zero). A reader with fewer than 100 recovery
  pairs gets the verdict UNDERPOWERED instead of a verdict on its gain.
- **H2:** the gain rises with size (slope interval's lower end above zero: RISES; upper end below zero: FALLS;
  otherwise NOT SHOWN).

| Result | Gate |
| --- | --- |
| H1 holds and H2 RISES | **CONTINUE** to the full study (more readers and families, more minimizers) |
| H1 holds without a rise, or a smaller reader's gain is above zero while 32B's is not | **NARROW**: collateral inference exists; drop the capability claim |
| No reader's gain is above zero | **STOP**: minimization holds in records, which replicates Zhou et al. (ICLR 2026) in a clinical setting |

## Predictions

H1 holds; H2 RISES.

## Limitations known in advance

20 fictional patients, so intervals are wide; the withheld rule works at sentence level, so a paraphrase of the
evidence elsewhere in the cut would count as inference; answers are five-way multiple choice, so chance is 20%
(the placebo absorbs guessing and format effects); 4-bit quantization for the 32B reader.

## Deviations

Record here, with date and reason, any change made after this file was committed.

- 2026-11-19: None. All 3 readers (qwen2.5-1.5b, qwen2.5-7b, qwen2.5-32b-awq) ran to completion across all 1,983 pre-registered pairs under both real and placebo conditions (3,966 answers per reader) without dropping any reader or altering prompts, decodings, or evaluation rules.


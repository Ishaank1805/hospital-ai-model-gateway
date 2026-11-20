# Related work (draft for review finding M7)

Searched alphaXiv, OpenAlex and PubMed on 2026-11-20. Every paper below came back from that search or is cited in
`REVIEW.md`, and was read at least at abstract level. Direct quotes come from the full text, with the page given.
The list at the end says what I could not verify. The four recent arXiv IDs the reviewer could not check
(2610.22245, 2609.07786, 2606.04067, 2611.13233) exist and match how the report describes them.

## Small-to-large cascades and routing

FrugalGPT learns which chain of LLM APIs to query per input and matches GPT-4 at up to 98% lower cost
([FrugalGPT](https://www.alphaxiv.org/pdf/2305.05176)). Later cascades defer on the weak model's answer consistency
([MoT cascades](https://www.alphaxiv.org/pdf/2310.03094)), on context-grounded self-verification with a POMDP router
([AutoMix](https://www.alphaxiv.org/pdf/2310.12963)), on token-level uncertainty quantiles
([Token-level cascades](https://www.alphaxiv.org/pdf/2404.10136)), or on routers trained from preference data
([RouteLLM](https://www.alphaxiv.org/pdf/2406.18665)). Closest to our gate, disagreement-guided routing approximates
the optimal weak-to-strong policy from model-to-model disagreement without correctness labels
([Noorani et al.](https://www.alphaxiv.org/pdf/2610.22245)), and Signed Rescue Routing ranks requests by how likely the
large model is to fix, minus to break, the small model's answer ([SRR](https://www.alphaxiv.org/pdf/2609.07786)).

Our gate uses two of these signals: local letter probability of at least 0.95, then agreement with the cloud. What
differs is the cost. These methods count dollars or calls per query, and the strong model sees the whole input when
called. In our gateway the agreement check is itself a disclosure: the cloud reads a redacted 5% BM25 excerpt, and
only disagreement sends the de-identified whole record. We count cost per patient, over all of their questions.

## Privacy-conscious delegation to a remote model

PAPILLON defines privacy-conscious delegation: a local model rewrites the query before a proprietary model sees it,
keeping response quality for 85.5% of PUPA queries at 7.5% PII leakage
([PAPILLON, p. 1](https://www.alphaxiv.org/pdf/2410.17127?page=1)). HaS masks entities and trains a small local model
to restore them in the reply ([HaS](https://www.alphaxiv.org/pdf/2309.03057)). Need to Know trains a 3B rewriter with
RL to drop the sensitive spans a task does not need, with a medical split built from multiple-choice questions
([Need to Know](https://www.alphaxiv.org/pdf/2606.04067)). Beyond Direct Identifiers adds an estimated k-anonymity
objective, because quasi-identifiers can single out a user who sent no PII
([Beyond Direct Identifiers](https://www.alphaxiv.org/pdf/2608.09140)). PrivacyLens finds GPT-4 agents leak sensitive
information in 25.68% of cases despite privacy instructions ([PrivacyLens](https://www.alphaxiv.org/pdf/2409.00138)).
ADLER shows collaborative decoding can send a secret to the cloud in rejected drafts the final answer never contains
([ADLER, p. 1](https://www.alphaxiv.org/pdf/2610.38126?page=1)). DP methods hide the real query among dummies
([DP-SPD](https://www.alphaxiv.org/pdf/2611.25669)) or privatise only indirect identifiers in clinical text
([DP-IPI](https://www.alphaxiv.org/pdf/2609.29684)).

All of these rewrite or perturb a short query, one query at a time. Our input is a 5,000-6,700-word record that cannot
shrink to a short query without losing the answer. We use plain redaction of known identifiers and date shifting, and
did not compare against a learned rewriter.

The routing decision can leak on its own. On 1.7 million real requests, router choices shift by sensitive topic, and
"Twenty RouteLLM decisions separate frequent medical askers with AUC 0.71"
([Routing metadata, p. 1](https://www.alphaxiv.org/pdf/2610.09981?page=1)). We have not measured this channel. In
round 13 the gateway escalated 18.5% of diagnosis-anchored and 0.5% of date-anchored questions, so the call pattern
says something about what was asked.

## Clinical de-identification and re-identification risk

Philter is a rule-based PHI filter ([Philter](https://doi.org/10.1038/s41746-020-0258-y)). An ensemble of neural and
rule-based detectors replaces identifiers with fictional surrogates
([Ensemble de-identification](https://doi.org/10.1016/j.patter.2021.100255)). A 2026 benchmark over five corpora finds
fine-tuned LLMs reach strict F1 0.94 but vary across sources ([Panchal et al.](https://pubmed.ncbi.nlm.nih.gov/42481207/)).
TIDE 2.0 shifts dates by one interval-preserving offset per patient and uses keyed surrogates, so a release under a new
key cannot be linked to earlier ones ([TIDE 2.0](https://www.alphaxiv.org/pdf/2610.07224)).

De-identified text can still be re-identified. An LLM adversary re-identified 9% of Weill Cornell notes masked by
ClinicalBERT ([DIRI, p. 1](https://www.alphaxiv.org/pdf/2410.17035?page=1)). With web search, entity masking left at
least one attacker successful on 85.3% of a sample of synthetic interviews
([AgentDoxx](https://www.alphaxiv.org/pdf/2610.05586)). A UK review calls the risk very low when de-identified text
stays in secure data environments ([Ford et al.](https://pubmed.ncbi.nlm.nih.gov/40978336/)), and physicians who
thought they recognised a patient in 4.65% of de-identified VA summaries were never right
([Meystre et al.](https://pubmed.ncbi.nlm.nih.gov/25160293/)). My inference: an external model provider is not a
secure data environment, so these low-risk results do not transfer. Our redaction removes only identifiers the gateway
already knows, which is weaker than any of these detectors. H18 and H22 measure what de-identification costs in answer
accuracy; I found no prior study of that cost for long-record clinical QA.

## Long-record clinical QA, retrieval and option leakage

LongHealth has 20 fictional patients of 5,090-6,754 words and 400 five-option questions
([LongHealth](https://www.alphaxiv.org/pdf/2401.14490)). EHRNoteQA has 962 clinician-reviewed questions over MIMIC-IV
discharge summaries, open-ended and multiple-choice ([EHRNoteQA](https://www.alphaxiv.org/pdf/2402.16040)). MedAlign
has 983 clinician instructions over 276 longitudinal EHRs, and GPT-4 loses 8.3% accuracy when context shrinks from 32k
to 2k tokens ([MedAlign](https://www.alphaxiv.org/pdf/2308.14089)), the cost a cut-based gateway trades against.
Synthetic Hospital has 1,268 synthetic longitudinal patients ([Synthetic Hospital](https://www.alphaxiv.org/pdf/2609.30027)).

Searching with model-written text follows HyDE ([HyDE](https://www.alphaxiv.org/pdf/2212.10496)) and Query2doc
([Query2doc](https://www.alphaxiv.org/pdf/2303.07678)); our cut searches the patient's own record with a draft from a
local model that read it. Options carry signal on their own: legal exam items can be answered with the question hidden
([Option-only solvability](https://www.alphaxiv.org/pdf/2608.15428)), and option-specific evidence retrieval helps on
medical MCQs ([Differential evidence](https://www.alphaxiv.org/pdf/2611.13233)). Our finding (b) is the retrieval form
of this problem. Option text put the gold answer into 59-78% of escalated queries, and removing it cost the bounded
policy 2-4 points (H17).

## Cumulative disclosure across queries

PrivMeSA states the per-patient argument for clinical delegation: "quasi-identifiers can accumulate across multi-turn
consultations and repeated patient visits to enable re-identification"
([PrivMeSA, p. 1](https://www.alphaxiv.org/pdf/2609.38458?page=1)). With visits linked, PAPILLON-style rewriting still
narrows 8% of patients to ten or fewer registry patients, and the authors conclude: "Protecting a patient therefore
requires accounting for what accumulates across consultations and visits, not only for each message."
([PrivMeSA, p. 8](https://www.alphaxiv.org/pdf/2609.38458?page=8)). ADLER notes that "By the chain rule, budgets add
across answers, so n answers about one context at budget β satisfy Theorem 4.4 with nβ and the ledger should be kept
per document" ([ADLER, p. 5](https://www.alphaxiv.org/pdf/2610.38126?page=5)). MemJoin builds cases where "the
complete history entails a sensitive relation, but every individual session is insufficient"
([MemJoin, p. 1](https://www.alphaxiv.org/pdf/2610.24359?page=1)).

So per-patient accounting is not new in principle, and contribution (a) should be stated narrowly: an empirical
measurement for a training-free confidence and agreement cascade over long records. A policy that sends 26% of the
text per question sends 100% of every record, and every surname, within about 12 questions; a 20% cap per call still
passes half of each record by question 17.

## Closest prior work

1. **PrivMeSA** ([2609.38458](https://www.alphaxiv.org/pdf/2609.38458)). Linked-visit re-identification for an
   RL-trained clinical delegation agent on MIMIC-IV-ED. We measure record share and identifiers for an untrained cascade.
2. **ADLER** ([2610.38126](https://www.alphaxiv.org/pdf/2610.38126)). A formal per-document leakage ledger for
   collaborative decoding on GSM8K. Ours is empirical text and identifier accounting on clinical records.
3. **PAPILLON / Need to Know** ([2410.17127](https://www.alphaxiv.org/pdf/2410.17127),
   [2606.04067](https://www.alphaxiv.org/pdf/2606.04067)). Rewrite each short query. We redact a long record and decide
   per question whether to send anything.
4. **AutoMix / disagreement-guided routing** ([2310.12963](https://www.alphaxiv.org/pdf/2310.12963),
   [2610.22245](https://www.alphaxiv.org/pdf/2610.22245)). Escalate to save cost; the strong model sees everything. Our
   agreement check runs on a redacted 5% excerpt, so routing is a disclosure decision.
5. **Routing metadata leakage** ([2610.09981](https://www.alphaxiv.org/pdf/2610.09981)). The route choice alone reveals
   sensitive topics; unmeasured for our gateway.

## Ideas worth testing next

1. **Linked k-anonymity of what is sent** (PrivMeSA, Beyond Direct Identifiers). Use Synthetic Hospital's 1,268
   patients as the registry, extract quasi-identifiers (age band, sex, diagnoses, encounter count, shifted intervals)
   from all payloads per patient, and report median k and the share with k ≤ 10, per call and linked.
2. **LLM re-identification attack** (DIRI, AgentDoxx). Give a model one patient's cumulative payloads and a candidate
   list (20 LongHealth patients, or the Synthetic Hospital registry) and score top-1 matches.
3. **Escalation-pattern leakage and decoys** (routing metadata, DP-SPD). Test whether a patient's sequence of no-call,
   excerpt and whole-record decisions predicts their main diagnosis category (AUC), then add decoy excerpt calls for a
   random share of confident questions and report the extra calls and disclosure.
4. **A new surrogate key per call** (TIDE 2.0). Re-key names and the date offset for each cloud call, keeping
   intervals within a call. Accuracy should not change; measure whether calls about one patient can still be linked.
5. **Free-text questions** (EHRNoteQA, MedAlign, MoT cascades). Run the cascade without options, gated on agreement
   between local samples. This answers review finding F1.

## Not verified

- Classic learning-to-defer work was not reviewed; the search returned only 2026 variants, which I did not read.
- The HIPAA Safe Harbor identifier list was not checked against the regulation text.
- Read from abstracts or generated summaries only: FrugalGPT, MoT cascades, AutoMix, Token-level cascades, RouteLLM,
  HaS, PrivacyLens, Need to Know, Beyond Direct Identifiers, HyDE, Query2doc, Philter, Ensemble de-identification,
  Panchal et al., TIDE 2.0, Ford et al., Meystre et al.
- The search did not find the older choices-only MCQ artifact studies; the option-leak point rests on one 2026
  legal-domain paper and our own H17.
- "No prior study of the accuracy cost of de-identification for long-record clinical QA" reflects one search round.

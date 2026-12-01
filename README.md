# Hospital Model Router

**Can a hospital use a stronger external language model without giving away its patients?**

Hospitals pair a small on-site model with a stronger external model and send part of a patient's record out when
the local model is unsure. Such gateways are judged one question at a time. We follow the patient instead, the
way a provider's logs do, and show that a gateway that passes every per-question test still discloses the whole
patient. We then show why standard privacy audits miss this, and fix it.

Ishaan Karan · Vikesh Kansal · Anivarth Varma — IIIT Hyderabad

## Main findings

| | Finding | Key numbers |
|---|---|---|
| 1 | **A local-first gateway works per question.** A Qwen3.5-2B model answers inside the hospital and escalates to Qwen3.5-9B only on low confidence or disagreement. | Non-inferior to the external model reading the whole record (94.3% and 96.0% on 1,343 pre-registered new questions); 74–83% of questions never leave the hospital. |
| 2 | **Judged per patient, it leaks the patient.** | Within a 20-question session the whole record reaches the provider for 20 of 20 patients; facts that were never sent are inferred (+12.8 to +21.8 points over a placebo); 91–96% of patients are re-identified among ten look-alike registry candidates (chance 10%); the questions alone identify 69–74%. |
| 3 | **Single-model privacy audits are length-confounded.** | On payloads where one contains the other, the 9B attacker's re-identification *falls* from 93.9% to 60.2% while MediPhi (74.5% → 91.8%) and name-matching attackers (90.3% → 99.6%) rise. A single model attacker certifies the leakiest payload as the safest. |
| 4 | **Shortening alone does not protect identity.** | 1,000 randomly chosen characters re-identify 57–62% of patients among all 1,268 in the registry; relevant lines are no less identifying than random ones but are 7–15 points more accurate. |
| 5 | **Fix: send generalised evidence, not records.** An on-site, dataset-agnostic lookup sends a short question-relevant excerpt with registry diagnoses and medications generalised to categories. | +19.5 points accuracy on Synthetic Hospital (64.6% → 84.1%); registry re-identification 83.9% → 37.7%, the level the questions alone reveal; inference of unsent conditions 82.9% → 62.7%; no change on LongHealth (−1.3, n.s.). |

All results are on synthetic or fictional patients (Synthetic Hospital v1.3, LongHealth, Asclepius). Intervals are
patient-clustered bootstrap 95% CIs.

## What is in this branch

```
papers/
  patient-level-privacy/        "Small Requests, Large Disclosures" — findings 1–2 (paper.tex, paper.pdf, protocol)
  generalised-evidence/         "Send Generalised Evidence, Not Records" — findings 3–5 (paper.tex, figures)
presentation/                   final talk (PDF) and its LaTeX/Beamer source
experiments/
  01-local-first-gateway-and-disclosure-rounds/       the gateway, rounds 2–20: accuracy, confidence gate,
                                                      date shifting, re-identification, defences, Presidio
  02-patient-level-privacy-and-generalised-evidence/  per-patient evaluation, audit reliability (rounds 21–27),
                                                      dataset-agnostic lookup, generalisation, budget frontier
  03-session-privacy-and-delegation/                  delegation protocols, LongHealth context, model scale,
                                                      withheld-fact inference, abstention, selector QA, calibration
  04-evidence-selector/                               PubMedBERT evidence selector (training, evaluation)
  05-kg-mention-selection/                            mention-based compaction and the KG selector
  06-deidentification-and-retrieval/                  Presidio / pyDeid / Laya de-identification, Laya
                                                      minimisation, MedRAG and Laya retrieval
  07-routing-and-model-side/                          routers, early-exit probe, calibration, reasoning graphs,
                                                      context vs a better model, retrieval and adaptation
docs/audit-clarifications.md    independent audit of every experiment branch
scripts/                        download_models.sh, download_data.sh
REPLICATION.md                  setup and how to reproduce every result
```

### Where each result in the presentation comes from

| Presentation section | Folder |
|---|---|
| Gateway design, development rounds, accuracy confirmation | `experiments/01-…` (`reports/disclosure-gateway/`, `reports/draft-retrieval/`) |
| Disclosure accumulation, withheld-fact inference, abstention | `experiments/03-…` (`reports/session_abstention/`, `reports/collateral_inference/`) and `experiments/02-…` |
| Re-identification and additional identity analyses | `experiments/01-…` (rounds 14–20, Presidio) |
| Audit reliability: 9B vs MediPhi vs name matching | `experiments/02-…` (`disclosure_pilot/r26.py`, `r27.py`, `vk/`) |
| The fix: generalised lookup, frontier, full comparison | `experiments/02-…` (`disclosure_pilot/r25.py`, `budget_sweep.py`, `generic_lookup.py`) |
| De-identification, evidence selection, generalisation of selection | `experiments/06-…`, `experiments/04-…`, `experiments/03-…` (`reports/selqa300`, `reports/retrain`, `reports/calib`) |
| Mention compaction | `experiments/05-…` |
| Context requirements, robustness across scale, delegation | `experiments/03-…` (`reports/longhealth*`, `reports/knowledge_dependence`, `reports/delegation`), `experiments/07-…/context-vs-better-model` |
| Model-side methods, routing, approaches without a gain | `experiments/07-…`, `experiments/06-…` |
| Methodological safeguards | `docs/audit-clarifications.md` |

Every number in the papers and the presentation comes from a results file committed in these folders.
`experiments/02-…/README.md` maps each run ID to its script and log.

## Other branches

Each branch holds one research direction that was explored but is not part of the final story. Every folder is a
complete snapshot of one experiment: its code, configuration, pre-registration and saved results.

| Branch | Experiments | What it explored |
|---|---|---|
| `evidence-escalation-and-verification` | 32 | Compact evidence packing, ranked chart evidence, verifier headroom and agreement, batched consultation, answer-choice cues, per-chart LoRA |
| `temporal-disclosure-and-leakage` | 23 | Date masking and indirect timeline cues, cumulative temporal leakage, disclosure filters and ledgers, session caps, longitudinal attacks |
| `onset-and-lookup-development` | 19 | The path to the final lookup: onset locators, encounter location, terminology expansion, 2B-guided lookup, lookup-only and hybrid escalation, budget sweeps |
| `routing-and-cost` | 16 | Disagreement-based and ranked routing, worker routing, routing cost curves, multimodal tool routing, a routing literature review |
| `medical-reasoning-budgets` | 13 | Rationale and reasoning budgets for MediPhi and Qwen, answer revision, test-time reasoning |
| `evidence-grounding` | 5 | Grounding clinical-trial and literature claims in annotated evidence |

### Original branch history

The repository previously had 68 working branches, one per experiment round. Each was preserved exactly, with its
full commit history, as a tag named `archive/<old-branch-name>` (for example `archive/vikesh/exp/round-8-bounded-contrast-escalation`).
List them with `git ls-remote --tags origin 'archive/*'` and restore one with
`git checkout -b <name> archive/<old-branch-name>`. Nothing was deleted.

## Quick start

```bash
git clone https://github.com/Ishaank1805/hospital-ai-model-gateway.git
cd hospital-ai-model-gateway
bash scripts/download_data.sh            # LongHealth, Synthetic Hospital, Asclepius, MedQA, MIRAGE, PubMedQA
bash scripts/download_models.sh core     # Qwen3.5-2B, Qwen3.5-9B, MediPhi-Instruct
```

Then follow [REPLICATION.md](REPLICATION.md).

# MAI-DxO and SDBench follow-ups (2026)

- Microsoft AI news post, "Building Medical Superintelligence", 22 Oct 2026: https://microsoft.ai/news/building-medical-superintelligence/ (read through the WebFetch extractor, so quotes are the extractor's wording, not verbatim).
- Science paper, "Sequential diagnosis with language models", DOI 10.1126/science.aeh7930: https://www.science.org/doi/10.1126/science.aeh7930. Not read: science.org returned HTTP 403. Its numbers below come from secondary coverage: TechTimes (https://www.techtimes.com/articles/329478/20261026/microsoft-ai-beats-physicians-diagnosis-83-accuracy-lower-cost-science.htm), unite.ai (https://www.unite.ai/microsoft-diagnostic-ai-outperforms-generalist-physicians-in-science-study/), TechEnclave (https://techenclave.com/news/items/microsoft-reports-diagnostic-ai-gains-on-retrospective-cases-with-a-patient-study-next), and a Japanese report (https://www.sbbit.jp/article/cont1/187717). Those outlets agree on the headline numbers but not on every cost figure.
- SDBench site https://microsoft.github.io/sdbench and repository https://github.com/microsoft/sdbench (read through the extractor).
- arXiv preprint https://arxiv.org/abs/2506.22405: v2 is the latest arXiv version listed. The Science paper is a separate, later document with different numbers.
- Independent follow-up GraphDx, arXiv:2607.15280 (https://arxiv.org/abs/2607.15280): full PDF read via curl and pdftotext.
- Critique by Cornford and Cross (https://cornfordandcross.com/healthcare-operations/microsoft-s-ai-study-the-results-depend-on-what-was-measured/): read through the extractor.

## What changed since the 2025 preprint

Venue moved from arXiv to Science, published 22 Oct 2026 according to Microsoft and the secondary coverage. The headline model moved from o3 to GPT-5. Microsoft's post says gains "persisted and improved" with GPT-5.5 but gives no figure for it.

Numbers as the secondary coverage reports them from the Science paper, 304 NEJM cases unless stated:

| Setting | Accuracy | Cost per case |
|---|---|---|
| MAI-DxO, GPT-5, no budget | 83.2% | $5,431 |
| MAI-DxO, budget-constrained, first setting | 80.9% | $2,241 |
| MAI-DxO, budget-constrained, second setting | 79.6% | $1,303 |
| MAI-DxO, "diagnostic excellence" config | 84.5% | $8,945 |
| Physicians, closed-book (56 held-out cases) | 22.3% | $3,049 |
| Physicians, open-book | 36.1% | $4,725 |
| Best individual physician | 51.8% | not listed |
| ED: MAI-DxO, no budget (MIMIC-IV-ED, 325 encounters) | 80.3% | $4,979 |
| ED: MAI-DxO, budget-constrained | 73.2% | $2,634 |
| ED: generalist physicians | 46.8% | $3,400 |
| ED: best individual physician | 62.5% | not listed |

Microsoft's post gives the same headline pairs: 83% against 22% and 36%, "about 3.7 and 2.3 times more accurate", and 80% against 47% on ED cases, "more than 1.7 times higher". Per TechTimes, chain-of-debate orchestration added 7.9 points on NEJM cases and 4.4 on ED across GPT-4.1, GPT-5 and GPT-5.5. Physicians asked a mean of 5.6 questions before their first test, and MAI-DxO asked 25.5 (TechTimes). The Cornford and Cross critique cites GPT-5 alone at 78.9% on NEJM, which would make orchestration worth about four points. The two figures use different baselines, so treat both as unverified.

The cost basis changed. The 2025 preprint priced tests from a 2023 price table of a large US health system, and physicians averaged $2,963. The Science version reportedly uses CPT-based pricing from a Kaiser Permanente Washington charges file, and physician costs are $3,049 or $4,725 depending on condition. Preprint and Science costs should not be compared directly.

## Data and code availability

- SDBench code is on GitHub under the MIT license. The repository has a five-case synthetic dataset that its README says "should not be used to report diagnostic performance." The NEJM data is not included and needs a licence from NEJM. The MIMIC-IV-Ext-SDBench v1.0.0 set is on PhysioNet and needs credentialing and a data use agreement.
- The repository's default cost model uses gpt-5-mini estimates. Its README says these run "40-50% higher than the grounded estimates used in our paper," which are matched to a public hospital charge master. The default baseline agent is GPT-5 via OpenRouter (site).
- Microsoft says it is releasing SDBench for "select NEJM cases", including the Gatekeeper, Judge and cost code. No release date is given for MAI-DxO itself.
- Observed: the repository showed one commit and no releases when fetched.

## Limitations

Stated by the sources:
- Microsoft: "Benchmarks matter, but the true test is performance in real clinical environments." Costs are "estimated test costs."
- TechTimes, summarizing the paper: a simulated comparison that omits uncertain histories, imaging, pathology and patient rapport; retrospective evaluation on archived cases; no claim of superiority over specialists or teams; the judge scores at disease level and does not assess treatment appropriateness or safety; the Gatekeeper's synthetic-result assumption is not directly tested.
- TechTimes also reports that all 15 co-authors are Microsoft employees with equity, and that no external funding was secured. I did not verify this against the paper.

Observed:
- Every author is at Microsoft (per the critique), and I found no independent rerun of the Science results. My searches found no independent replication on SDBench. The only independent work found is GraphDx. Cornford and Cross make the same point that peer review is not replication.
- The benchmark measures test-ordering and diagnostic accuracy on historical text, not patient outcomes. The critique notes this and also that false positives on healthy patients cannot be measured, because the cases contain none.
- Most numbers come from press coverage of a paper I could not open, and secondary sources disagree on several (see table notes).

## Independent follow-up: GraphDx

GraphDx (Tan S et al., Shandong University and others; arXiv:2607.15280; the abstract page lists Findings of ACL 2026) is an independent method that uses MAI-DxO as a baseline. It does not use the NEJM SDBench data. It runs in ClinicSim, a simulator that borrows AgentClinic's dialogue and SDBench's cost framing, on MedQA and MIMIC-IV, with DeepSeek-V3, Kimi-k2 and Llama-3.3. The PDF's stamp reads "8 Apr 2026" while the identifier suggests July 2026, so the date is unclear (observed).

Reported MAI-DxO numbers, from the paper:
- MedQA, DeepSeek-V3: score 8.05, cost $2460, 9.51 turns.
- MedQA, Llama-3.3: score 5.38, which the paper calls "performance collapse".
- MIMIC-IV: MAI-DxO cost $1497 for DeepSeek-V3, against $340 for GraphDx (the sentence does not name the model for $340).

The paper says the MAI-DxO baseline "struggles significantly" on MIMIC-IV, "likely due to the complexity of real clinical notes confusing the multi-agent debate mechanism." GraphDx's abstract claims success rates "from 50--68% to 79--93%" and test costs cut "20--54%". MAI-DxO was re-implemented by the GraphDx authors, so these comparisons may not reflect Microsoft's prompts.

## Relevance to our project

- The SDBench repository is MIT-licensed and could serve as a harness for our cost-aware routing experiments. The NEJM and MIMIC data need licences or credentialing, and no patient data may leave the hospital. The default cost estimator is 40 to 50% above the grounded one, so we would pin the grounded cost model.
- The headline moved from o3 to GPT-5 within a year, so any router result is tied to a model version. We should re-run the router evaluation on each model swap.
- Test-cost savings are not our objective. Our gateway also trades off privacy and disclosure, which these benchmarks do not measure, so our own metric needs both.
- GraphDx's Llama-3.3 result, a score of 5.38, suggests that orchestration alone may not rescue a small model. That matters because our local tier is small. The MIMIC result suggests that noisy real notes can break a debate-style orchestrator, which is the case we care about.
- The evaluations are retrospective and simulated, and the physician comparison is closed-book generalists. A clinician-in-the-loop or prospective check is needed before any routing claim goes near patients.

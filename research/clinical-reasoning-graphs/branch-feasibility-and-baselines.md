# Clinical reasoning graph routing feasibility

The experiments establish that compact models can execute clinical reasoning graphs on a single RTX 2080 Ti. The tested graph workflows did not establish a reliable accuracy gain over direct reasoning. The benchmark evidence supports a feasibility and failure-mode study.

| Study | Main controlled comparison | Accuracy difference in percentage points (95% paired bootstrap interval) |
|---|---|---:|
| LongHealth, 100 questions across 20 patients | All-strong graph with structural fallback vs direct strong | +4 (−1 to +10) |
| LongHealth, same cohort | Node routing vs small nodes with strong synthesis, both with fallback | −2 (−6 to +2) |
| MedQA, 100 questions with full vignettes | Routed graph with fallback vs single-model reasoning | −2 (−13 to +9) |
| MedQA, 40 disjoint questions | Case-specific subtasks vs fixed subtasks on the same graph | +7.5 (−5 to +20) |
| MedQA, same 40 questions | Graph dependencies vs independently executed subtasks | 0 (−7.5 to +7.5) |
| MedQA, same 40 questions | Targeted vs random upgrade of one node | −2.5 (−12.5 to +5) |
| MedQA, 80 additional disjoint questions | Two-branch review vs flat review with the same generation cap | 0 (−6.25 to +6.25) |
| MedQA, same 80 questions | Graph review on the lowest-confidence quarter vs initial reasoning | 0 (−3.75 to +3.75) |

Free-form planning produced structurally valid graphs for 72 of 100 LongHealth and 82 of 100 MedQA questions. Constraining planning to three typed subtasks produced usable plans for 39 of 40 questions in the subsequent MedQA sweep. That sweep reached 55% with direct reasoning and 45% with its best graph variants.

In the final verification study, initial reasoning scored 53.75%. Full graph and flat review both scored 52.5%. Reviewing the 20 lowest-margin answers with the graph fixed one error and overturned one correct answer. Under the logged sequential execution, mean model-call time rose from 10.17 to 11.89 seconds per question and mean inference tokens rose from 970 to 1,411. The margin-based policy was replayed offline using cohort-wide ranking. The generation cap was matched between full review arms, while repeated context raised input tokens in graph review.

The data support these conclusions for the tested small models, workflows, and benchmark cohorts. Usable plan rates measure structural or formatting compliance. Clinical fidelity requires clinician reference workflows or independent expert review. The experiments measure benchmark answers, and hospital effectiveness remains untested.

See [the controlled results](controlled-results.md) for the early experiments. The nine-arm sweep is run 9dd40054-b3ce-447d-93e7-67d1b68a1448. The verification study is run 0ec416f5-312b-4509-8a82-2b47e1121f56.

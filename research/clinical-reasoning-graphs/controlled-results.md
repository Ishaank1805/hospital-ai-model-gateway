# Dynamic medical reasoning graph experiments

Two 100-question studies tested graph generation, execution structure and
per-node model assignment on LongHealth chart QA and MedQA vignettes.
Qwen2.5-1.5B and 3B were the small and strong models. The corrected runs
use constrained option scoring. The MedQA graph nodes receive the original
vignette and answer options.

| Outcome | LongHealth | MedQA |
|---|---:|---:|
| Structurally valid generated graphs | 72% | 82% |
| Direct 1.5B | 63% | 49% |
| Direct 3B | 65% | 46% |
| Single-model 3B reasoning | — | 47% |
| All-strong graph | 48% | 38% |
| All-strong graph with direct 3B fallback | 69% | 44% |
| Small graph nodes with 3B synthesis and fallback | 68% | 45% |
| Sequential small nodes with 3B synthesis and fallback | 67% | 47% |
| Routed graph with 3B synthesis and fallback | 66% | 45% |

Without fallback, graph policies score invalid plans as failures. Fallback
reuses the paired direct 3B outcome only when structural validation fails.

The LongHealth all-strong graph with fallback gained 4 percentage points
over direct 3B (patient-bootstrap 95% interval −1 to +10). Mean tokens
increased from 867 to 3,365, including planning. The routed graph used
approximately 3,205 tokens and gained 1 point over direct 3B (−4 to +8).

On corrected MedQA, routed graph execution with fallback tied small graph
nodes with the same 3B synthesizer (0 points, paired question-bootstrap
interval −7 to +6). It gained 1 point over all-strong graph execution
(−8 to +10), and lost 2 points against single-model reasoning (−13 to +9).
Sequential execution gained 2 points over generated dependencies when
holding the small nodes and strong synthesizer fixed.

These studies establish execution feasibility. They provide no reliable
accuracy gain for the tested graph structure or node routing. Structural
checks cannot establish clinician agreement. Samples are small, and the
LongHealth sample is development data. The MedQA sample is exam QA.
The runs use generalist models. No hospital outcomes were measured.

Run IDs
- LongHealth inference: ec37ed73-569b-4df5-b83b-f2dea7796587
- LongHealth paired analysis: 3fd2ac88-9a26-4282-b107-874b3ce3bc81
- LongHealth fallback replay: b61bd69d-1486-4e75-a41d-ff52c36fa636
- Corrected MedQA inference: a93ee570-0f94-433c-b950-9f4f4e5bc98b
- MedQA reasoning control: 8a452222-4ee9-43c7-8e1a-8bbdc8475b3f

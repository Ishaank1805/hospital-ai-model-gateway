# Rescoring of committed results (step 1)

CPU only; no model was run. Each JSON is written by the script named, from files committed on the source branch
(recorded as `source_ref`). LongHealth data are fetched at the pinned commit and never committed.

| Output | Script | What it shows |
|---|---|---|
| `longhealth-letter.json` | `scripts/rescore_longhealth.py` | Ishaan's LongHealth and frontier answers scored by the chosen letter as well as by option text. Under the letter rule, the Llama and Gemma "capability tax" slopes are NOT SHOWN; Qwen holds only narrowly. |
| `evidence-recall-cuts.json` | `scripts/evidence_recall_cuts.py` | Gold evidence kept by the BM25 cut for four query types and five cut sizes. At 10%: question only 0.538, question + options 0.815, question + correct option 0.743, question + wrong options 0.696. |
| `kg-content-scores.json` | `scripts/rescore_kg.py` | KG confirmation with the copied-question baseline (0.468), question-masked F1 and context coverage. Masked loss −1.71 [−2.36, −1.10]; the masked score is post hoc. |

Run with `uv run --isolated --no-project --with numpy python scripts/<script>.py` after placing
`data/external/longhealth/benchmark_v5.json` (sha256 `82d34d9d...`, LongHealth commit `479922279ce8`).

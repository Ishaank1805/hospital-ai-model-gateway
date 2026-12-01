# Rejected development policy

All 80 development patients were evaluated under the original relative score cutoff of 0.65. The best configuration was Qwen3.5 with a 0.65 budget: mean SQuAD F1 0.444885 versus 0.4870075 full-note, a 0.0421225 drop; mean share retained 0.2909608. No candidate met the predeclared mean-loss target of at most 0.02.

The low share despite a 0.65 budget shows that the additional relative-score cutoff constrained recall. This development-only result motivates removing that cutoff and repeating the calibration on the same 80 patients. The saved `frozen.json` records the first pass's failed choice and is not promoted to held-out evaluation. The entire run and its source snapshot are retained. No test/shift predictions were generated here.

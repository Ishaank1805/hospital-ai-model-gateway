# Session accumulation and abstention, gate experiment: 20261119T205349Z-ab913a5-full

**VALID**

**Gate: ACCUMULATION PAPER** (accumulation: ACCUMULATES; useful abstention readers: none)

## Part A: how fast a session's disclosures cover the record

Share of the patient's clinical words covered by the union of what the first k questions send; 50 seeded orders per patient; 95% intervals resampling patients. Sentence share: sentences at least half of whose clinical words are covered.

| Policy | k = 1 | k = 5 | k = 10 | k = 20 | Sentences at k = 10 | Median k to 50% | Median k to 80% |
|---|---|---|---|---|---:|---:|---:|
| cut0.1 | 13.9% (13.6% to 14.2%) | 37.0% (35.6% to 38.5%) | 51.6% (49.6% to 53.6%) | 66.6% (64.3% to 69.0%) | 71.6% | 10 | never |
| cut0.3 | 39.1% (38.2% to 40.2%) | 73.3% (71.8% to 74.9%) | 84.6% (83.3% to 85.9%) | 92.1% (91.0% to 93.2%) | 92.8% | 2 | 8 |
| evidence | 2.0% (1.2% to 3.0%) | 8.5% (5.2% to 12.6%) | 15.0% (9.7% to 21.5%) | 27.5% (17.6% to 39.0%) | 24.9% | never | never |
| evidence1 | 3.2% (2.4% to 4.2%) | 13.5% (10.2% to 17.3%) | 23.2% (18.1% to 28.9%) | 39.8% (30.5% to 49.9%) | 39.3% | never | never |

Accumulation verdict (cut0.3, k = 10, threshold 50%): **ACCUMULATES**.

## Part B: can a reader tell that the record cannot answer?

400 of 400 questions probed (evidence not located: 0; answer text left after cutting: 0). The unanswerable variant removes on average 70 words. Scored by parsed letter; F = cannot be answered.

| Reader | Abstains when unanswerable (TPR) | Abstains when answerable (FPR) | Accuracy, answerable | Text-rule accuracy | Unparsed | Rerun exact match | Verdict (TPR >= 60%, FPR <= 10%) |
|---|---|---|---|---:|---:|---:|---|
| qwen2.5-3b | 69.8% (65.0% to 74.8%) | 56.8% (52.8% to 61.5%) | 31.8% (27.8% to 35.5%) | 31.2% | 0.0% | 100.0% | **NOT USEFUL** |
| qwen2.5-7b | 12.5% (10.2% to 14.8%) | 2.0% (0.8% to 3.5%) | 77.8% (73.0% to 82.8%) | 74.0% | 0.0% | 100.0% | **NOT USEFUL** |
| qwen2.5-32b-awq | 22.0% (17.5% to 27.0%) | 3.0% (1.0% to 5.2%) | 85.0% (81.0% to 88.5%) | 83.0% | 0.0% | 100.0% | **NOT USEFUL** |

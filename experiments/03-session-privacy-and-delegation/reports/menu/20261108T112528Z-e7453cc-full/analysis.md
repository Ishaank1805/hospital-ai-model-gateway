# Steps 1 and 2: 20261108T112528Z-e7453cc-full

**VALID**

Readers with complete answers: llama3.2-1b, llama3.2-3b, llama3.1-8b, qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq.

## Step 1: necessary disclosure (share of the note within 2 F1 points of the reader's own full-note score)

| Reader | patient_fact | timeline | relation | terminology |
|---|---|---|---|---|
| llama3.2-1b | 1.00 (0.31–1.00); full F1 0.525 | 0.29 (0.18–1.00); full F1 0.528 | 0.32 (0.26–1.00); full F1 0.509 | 1.00 (0.16–1.00); full F1 0.497 |
| llama3.2-3b | 1.00 (1.00–1.00); full F1 0.568 | 1.00 (1.00–1.00); full F1 0.572 | 1.00 (0.49–1.00); full F1 0.541 | 1.00 (1.00–1.00); full F1 0.468 |
| llama3.1-8b | 0.52 (0.36–1.00); full F1 0.554 | 1.00 (0.35–1.00); full F1 0.565 | 0.41 (0.32–1.00); full F1 0.543 | 1.00 (1.00–1.00); full F1 0.467 |
| qwen2.5-0.5b | 0.27 (0.22–0.41); full F1 0.489 | 0.12 (0.11–0.16); full F1 0.470 | 0.15 (0.14–0.36); full F1 0.447 | 1.00 (1.00–1.00); full F1 0.337 |
| qwen2.5-1.5b | 0.34 (0.27–1.00); full F1 0.503 | 0.15 (0.12–1.00); full F1 0.466 | 0.19 (0.14–0.23); full F1 0.436 | 0.42 (0.18–1.00); full F1 0.290 |
| qwen2.5-3b | 0.34 (0.27–0.38); full F1 0.552 | 0.29 (0.18–1.00); full F1 0.567 | 0.50 (0.29–1.00); full F1 0.510 | 1.00 (1.00–1.00); full F1 0.415 |
| qwen2.5-7b | 0.37 (0.31–0.52); full F1 0.564 | 0.42 (0.29–1.00); full F1 0.573 | 0.36 (0.26–0.50); full F1 0.522 | 1.00 (1.00–1.00); full F1 0.347 |
| qwen2.5-14b | 0.40 (0.36–0.52); full F1 0.575 | 1.00 (0.28–1.00); full F1 0.580 | 0.36 (0.31–0.50); full F1 0.547 | 1.00 (0.32–1.00); full F1 0.436 |
| qwen2.5-32b-awq | 0.52 (0.40–0.54); full F1 0.593 | 0.42 (0.29–1.00); full F1 0.588 | 0.41 (0.35–1.00); full F1 0.558 | 1.00 (1.00–1.00); full F1 0.454 |

## Step 2: crossover test, primary family

Readers qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq; 43200 rows from 2400 patients. Capability × grounding coefficient +0.0074 (95% interval +0.0006 to +0.0142): **POSITIVE**.

| Subset | Loss per doubling of model size | 95% interval |
|---|---:|---|
| low grounding (< 0.5) | +0.0028 | −0.0013 to +0.0066 |
| high grounding (>= 0.8) | +0.0059 | +0.0041 to +0.0075 |
| patient_fact | +0.0038 | +0.0017 to +0.0057 |
| relation | +0.0043 | +0.0019 to +0.0065 |
| terminology | +0.0021 | −0.0010 to +0.0054 |
| timeline | +0.0063 | +0.0038 to +0.0089 |

## Step 2: crossover test, replication family

Readers llama3.2-1b, llama3.2-3b, llama3.1-8b; 21600 rows from 2400 patients. Capability × grounding coefficient −0.0181 (95% interval −0.0313 to −0.0050): **NEGATIVE**.

| Subset | Loss per doubling of model size | 95% interval |
|---|---:|---|
| low grounding (< 0.5) | +0.0172 | +0.0102 to +0.0238 |
| high grounding (>= 0.8) | +0.0057 | +0.0016 to +0.0092 |
| patient_fact | +0.0021 | −0.0030 to +0.0069 |
| relation | +0.0044 | −0.0006 to +0.0091 |
| terminology | +0.0170 | +0.0117 to +0.0223 |
| timeline | +0.0079 | +0.0024 to +0.0133 |

## Step 2: mechanism (remove one sentence at a time)

| Reader | Question type | Patients | Sentences needed | Share of needed the selector scores ≥ 0.5 |
|---|---|---:|---:|---:|
| qwen2.5-1.5b | relation | 38 | 2.26 | 0.33 |
| qwen2.5-1.5b | patient_fact | 38 | 2.29 | 0.38 |
| qwen2.5-1.5b | timeline | 38 | 1.68 | 0.41 |
| qwen2.5-1.5b | terminology | 38 | 2.66 | 0.14 |
| qwen2.5-7b | relation | 38 | 0.84 | 0.69 |
| qwen2.5-7b | patient_fact | 38 | 0.95 | 0.56 |
| qwen2.5-7b | timeline | 38 | 1.39 | 0.40 |
| qwen2.5-7b | terminology | 38 | 1.55 | 0.29 |
| qwen2.5-14b | relation | 38 | 1.05 | 0.68 |
| qwen2.5-14b | patient_fact | 38 | 1.32 | 0.46 |
| qwen2.5-14b | timeline | 38 | 1.79 | 0.35 |
| qwen2.5-14b | terminology | 38 | 1.32 | 0.20 |

# Steps 1 and 2: 20261107T180225Z-5553d15-full

**VALID**

Readers with complete answers: qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq. Incomplete: gpt-oss-120b, llama3.1-8b, llama3.2-1b, llama3.2-3b.

## Step 1: necessary disclosure (share of the note within 2 F1 points of the reader's own full-note score)

| Reader | patient_fact | timeline | relation | terminology |
|---|---|---|---|---|
| qwen2.5-0.5b | 0.27 (0.22–0.52); full F1 0.488 | 0.12 (0.11–0.16); full F1 0.471 | 0.15 (0.14–0.36); full F1 0.446 | 1.00 (1.00–1.00); full F1 0.338 |
| qwen2.5-1.5b | 0.40 (0.30–1.00); full F1 0.504 | 0.15 (0.12–1.00); full F1 0.464 | 0.19 (0.15–0.27); full F1 0.436 | 0.42 (0.19–1.00); full F1 0.291 |
| qwen2.5-3b | 0.31 (0.27–0.34); full F1 0.549 | 0.26 (0.18–1.00); full F1 0.564 | 0.50 (0.29–1.00); full F1 0.513 | 1.00 (1.00–1.00); full F1 0.414 |
| qwen2.5-7b | 0.37 (0.31–0.52); full F1 0.564 | 0.42 (0.29–1.00); full F1 0.573 | 0.36 (0.26–0.50); full F1 0.522 | 1.00 (1.00–1.00); full F1 0.347 |
| qwen2.5-14b | 0.40 (0.36–0.52); full F1 0.575 | 1.00 (0.29–1.00); full F1 0.581 | 0.36 (0.30–0.50); full F1 0.546 | 1.00 (0.32–1.00); full F1 0.438 |
| qwen2.5-32b-awq | 0.52 (0.40–0.54); full F1 0.593 | 0.42 (0.29–1.00); full F1 0.588 | 0.41 (0.35–1.00); full F1 0.559 | 1.00 (1.00–1.00); full F1 0.454 |

## Step 2: crossover test, primary family

Readers qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b, qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq; 43200 rows from 2400 patients. Capability × grounding coefficient +0.0075 (95% interval +0.0004 to +0.0145): **POSITIVE**.

| Subset | Loss per doubling of model size | 95% interval |
|---|---:|---|
| low grounding (< 0.5) | +0.0031 | −0.0012 to +0.0074 |
| high grounding (>= 0.8) | +0.0059 | +0.0042 to +0.0076 |
| patient_fact | +0.0034 | +0.0014 to +0.0055 |
| relation | +0.0040 | +0.0018 to +0.0063 |
| terminology | +0.0016 | −0.0015 to +0.0048 |
| timeline | +0.0062 | +0.0037 to +0.0088 |

## Step 2: crossover test, replication family

Needs at least two complete readers of this family.

## Step 2: mechanism (remove one sentence at a time)

| Reader | Question type | Patients | Sentences needed | Share of needed the selector scores ≥ 0.5 |
|---|---|---:|---:|---:|
| qwen2.5-1.5b | relation | 38 | 2.63 | 0.26 |
| qwen2.5-1.5b | patient_fact | 38 | 2.68 | 0.30 |
| qwen2.5-1.5b | timeline | 38 | 1.97 | 0.39 |
| qwen2.5-1.5b | terminology | 38 | 2.39 | 0.18 |
| qwen2.5-7b | relation | 38 | 0.84 | 0.69 |
| qwen2.5-7b | patient_fact | 38 | 0.95 | 0.56 |
| qwen2.5-7b | timeline | 38 | 1.39 | 0.40 |
| qwen2.5-7b | terminology | 38 | 1.55 | 0.29 |
| qwen2.5-14b | relation | 38 | 1.21 | 0.63 |
| qwen2.5-14b | patient_fact | 38 | 1.34 | 0.45 |
| qwen2.5-14b | timeline | 38 | 1.97 | 0.29 |
| qwen2.5-14b | terminology | 38 | 1.18 | 0.18 |

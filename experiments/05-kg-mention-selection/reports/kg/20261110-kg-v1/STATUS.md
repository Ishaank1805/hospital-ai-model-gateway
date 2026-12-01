# Invalid development attempt

No downstream QA or held-out evaluation was run from these extractions.

Initial Qwen2.5 extraction with FP16 and eager attention produced repeated exclamation marks instead of JSON. All 80 adapted-original outputs and all 80 improved-Qwen2.5 outputs failed parsing. Dependent feature jobs and the pending/in-progress Qwen3.5 trial were cancelled before using these outputs. Raw extractions and SLURM logs are retained. The raw-query fallback is not an acceptable recovery for numerically invalid inference.

Next action: test SDPA attention on the same RTX 2080 Ti and add a generation-logit guard that raises on NaN or positive infinity. Any corrected evaluation uses a new run directory. The 800 test and 600 shift patients remain untouched.

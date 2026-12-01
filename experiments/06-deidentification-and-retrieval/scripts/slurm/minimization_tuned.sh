#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface" PYTHONPATH="$PWD" USE_TF=0 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
LAYA_MODEL=$(.venv/bin/python -c 'import json; print(json.load(open(".cache/models.json"))["laya"])')
.venv/bin/python scripts/train_laya_medical.py --base-path "$LAYA_MODEL" --output checkpoints/laya_minimization
.venv/bin/python scripts/run_laya_selection.py --dataset data/laya_generated/calibration_notes.jsonl --model-path checkpoints/laya_minimization --output reports/laya_tuned_calibration_full.json
.venv/bin/python scripts/calibrate_laya_experiment.py --scores reports/laya_tuned_calibration_full.json --output reports/laya_tuned_threshold_full.json
.venv/bin/python scripts/run_laya_selection.py --dataset data/selector_test.jsonl --model-path checkpoints/laya_minimization --threshold-file reports/laya_tuned_threshold_full.json --output reports/laya_tuned_test_full.json
.venv/bin/python scripts/run_laya_selection.py --dataset data/selector_gold_curated_test.jsonl --model-path checkpoints/laya_minimization --threshold-file reports/laya_tuned_threshold_full.json --output reports/laya_tuned_curated_full.json
.venv/bin/python scripts/compare_laya.py --base reports/laya_base_test_full.json --tuned reports/laya_tuned_test_full.json --output reports/laya_minimization_comparison.json
.venv/bin/python scripts/compare_laya.py --base reports/laya_base_curated_full.json --tuned reports/laya_tuned_curated_full.json --output reports/laya_minimization_curated_comparison.json
.venv/bin/python scripts/run_laya_downstream.py --mode minimization --dataset data/selector_test.jsonl --base-report reports/laya_base_test_full.json --tuned-report reports/laya_tuned_test_full.json --output reports/laya_downstream_qa_full.json
.venv/bin/python scripts/run_laya_downstream.py --mode minimization --dataset data/selector_gold_curated_test.jsonl --base-report reports/laya_base_curated_full.json --tuned-report reports/laya_tuned_curated_full.json --output reports/laya_downstream_qa_curated_full.json
.venv/bin/python -m pytest -q -m 'not integration'

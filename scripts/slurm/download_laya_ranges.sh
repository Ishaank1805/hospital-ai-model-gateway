#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_XET=1
.venv/bin/python scripts/download_laya_ranges.py
.venv/bin/python scripts/download_models.py
.venv/bin/python -m pytest tests/test_laya_execution.py -q

#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" USE_TF=0 OMP_NUM_THREADS=1
.venv/bin/python scripts/preflight_laya_tokens.py

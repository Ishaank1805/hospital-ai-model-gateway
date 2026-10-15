#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
/usr/local/apps/python-3.12.4/bin/python3.12 scripts/prepare_laya_minimization.py

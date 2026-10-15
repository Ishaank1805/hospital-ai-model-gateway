#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -m pytest "$@" -q

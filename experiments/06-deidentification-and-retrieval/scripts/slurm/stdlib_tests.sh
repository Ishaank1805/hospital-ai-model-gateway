#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
/usr/local/apps/python-3.12.4/bin/python3.12 -m unittest discover -s tests -p test_laya_stdlib.py -v

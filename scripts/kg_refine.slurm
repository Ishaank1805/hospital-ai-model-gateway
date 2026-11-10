#!/bin/bash
#SBATCH --job-name=kg-refine
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=logs/refine-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
run="$1"
role="${2:-development}"
cache="${3:-}"
case "$role" in development|confirmation) ;; *) exit 1;; esac
hostname
.venv/bin/python scripts/kg_refine.py prepare --run "$run" --role "$role" --artifacts artifacts
.venv/bin/python scripts/kg_refine.py contexts --run "$run" --role "$role"
if test -n "$cache"; then
  .venv/bin/python scripts/kg_refine.py reuse --run "$run" --role "$role" --source-run "$cache"
fi
.venv/bin/python scripts/kg_refine.py answer --run "$run" --role "$role"
.venv/bin/python scripts/kg_refine.py report --run "$run" --role "$role"
if test "$role" = development; then
  .venv/bin/python scripts/kg_refine.py freeze --run "$run"
else
  .venv/bin/python scripts/kg_cli_smoke.py "$run"
fi

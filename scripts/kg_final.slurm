#!/bin/bash
#SBATCH --job-name=kg-heldout
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=logs/heldout-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
run="$1"
selected=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["extractor"])' "$run/frozen.json")
case "$selected" in qwen25|qwen35) ;; *) echo 'Invalid frozen extractor'; exit 1;; esac
hostname
for role in test shift; do
  for extractor in original "$selected"; do
    .venv/bin/python scripts/kg_eval.py extract --run "$run" --role "$role" --extractor "$extractor" --batch-size 4
    .venv/bin/python scripts/kg_eval.py features --run "$run" --role "$role" --extractor "$extractor" --artifacts artifacts
  done
  .venv/bin/python scripts/kg_eval.py contexts --run "$run" --role "$role"
  .venv/bin/python scripts/kg_eval.py answer --run "$run" --role "$role" --batch-size 8
  .venv/bin/python scripts/kg_eval.py report --run "$run" --role "$role"
done
.venv/bin/python scripts/kg_repeat.py "$run"
.venv/bin/python scripts/kg_cli_smoke.py "$run"

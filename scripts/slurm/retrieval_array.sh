#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --array=0-3%4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# The successful smoke dependency creates and validates this shared index.
test -f .cache/retrieval/medrag_corpus/bioasq_pilot/index/.cache/retrieval/models/MedCPT-Article-Encoder/identity.json
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD" USE_TF=0 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/run_retrieval_benchmark.py --split test --num-shards 4 \
  --shard-index "$SLURM_ARRAY_TASK_ID" --output "reports/retrieval/test-shard-${SLURM_ARRAY_TASK_ID}.json"

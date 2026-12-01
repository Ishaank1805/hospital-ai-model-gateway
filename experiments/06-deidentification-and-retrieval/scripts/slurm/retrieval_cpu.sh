#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" USE_TF=0 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [ -x .venv/bin/python ]; then
  .venv/bin/python "$@"
else
  /usr/local/apps/python-3.12.4/bin/python3.12 "$@"
fi

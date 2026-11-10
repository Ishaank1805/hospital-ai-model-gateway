#!/bin/bash
set -euo pipefail
if test -z "${SLURM_JOB_ID:-}"; then
  echo "GPU tasks require an Ada SLURM allocation" >&2
  exit 1
fi
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
if test -z "$gpu_names" || printf '%s\n' "$gpu_names" | grep -qv 'RTX 2080 Ti$'; then
  printf 'RTX 2080 Ti required; found:\n%s\n' "$gpu_names" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv

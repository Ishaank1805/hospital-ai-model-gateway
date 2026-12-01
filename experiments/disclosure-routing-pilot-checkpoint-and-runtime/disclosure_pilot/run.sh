#!/usr/bin/env bash
set -euo pipefail

source_root=/share1/anivarth/models
scratch_root=/scratch/anivarth/models
mkdir -p "$scratch_root"
df -h "$scratch_root"
nvidia-smi --query-gpu=name,memory.total --format=csv
command -v rsync
python3 --version

for entry in Qwen3.5-2B:15852e8c16360a2fea060d615a32b45270f8a8fc Qwen3.5-9B:c202236235762e1c871ad0ccb60c8ee5ba337b9a; do
    name=${entry%:*}
    revision=${entry#*:}
    source="$source_root/$name"
    destination="$scratch_root/$name-$revision"
    mkdir -p "$destination"
    if [[ -r "$source/.download-complete" ]]; then
        rsync -a --checksum "$source/" "$destination/"
    else
        echo "Waiting for Ada login to stage $name for Slurm job ${SLURM_JOB_ID:?}"
        for ((attempt=0; attempt<240; attempt++)); do
            [[ -f "$destination/.staged-$SLURM_JOB_ID" ]] && break
            sleep 10
        done
        test -f "$destination/.staged-$SLURM_JOB_ID"
    fi
    python3 - "$destination" "$revision" <<'PY'
import json
from pathlib import Path
import sys

folder, revision = Path(sys.argv[1]), sys.argv[2]
if (folder / ".download-complete").read_text().strip() != revision:
    raise ValueError("Checkpoint revision marker mismatch")
config = json.loads((folder / "config.json").read_text())
index = folder / "model.safetensors.index.json"
if index.exists():
    weights = set(json.loads(index.read_text())["weight_map"].values())
else:
    weights = {"model.safetensors"}
if not weights or any(not (folder / weight).is_file() or (folder / weight).stat().st_size == 0 for weight in weights):
    raise ValueError("Incomplete checkpoint")
print(json.dumps({"checkpoint": folder.name, "revision": revision,
                  "architecture": config["model_type"], "shards": len(weights),
                  "weight_bytes": sum((folder / weight).stat().st_size for weight in weights),
                  "status": "staged"}), flush=True)
PY
done

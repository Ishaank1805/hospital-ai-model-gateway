#!/usr/bin/env bash
# Fixed run command for this project: `bash scripts/orx_run.sh`. Each experiment branch sets its stage in experiment.env.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiment.env
export LH_DATA="${LH_DATA:-$HOME/lh-disclosure-data/benchmark_v5.json}"
export LH_OUT="${LH_OUT:-$HOME/lh-disclosure-results}"
export DTYPE_LOCAL DTYPE_CLOUD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -d "/data/$USER/models" ]; then  # the RTX 4090 host keeps data, models and the environment under /data/$USER
  B="/data/$USER"
  export LH_DATA="$B/data/benchmark_v5.json" SH_DB="$B/data/benchmark_v1.3.db" LH_OUT="$B/results"
  export LOCAL_MODEL="$B/models/${LOCAL_SHARED:-Qwen3.5-4B}" CLOUD_MODEL="$B/models/Qwen3.5-9B"
  nvidia-smi -L || true
  exec "$B/envs/lh-disclosure/bin/python" scripts/draft_retrieval.py "$STAGE"
fi
nvidia-smi -L || true
test -f "$LH_DATA" || { echo "missing LongHealth data at $LH_DATA" >&2; exit 2; }
if [ "$STAGE" = review2cpu ]; then  # CPU only: review-2 analyses on committed results
  D="${LH_OUT:-$HOME/lh-disclosure-results}/${ORX_COMMIT:0:12}"; mkdir -p "$D"
  REVIEW2_OUT="$D/review2-cpu.json" exec "$HOME/envs/lh-disclosure/bin/python" scripts/review2_cpu.py \
    "${SH_DB:-$HOME/datasets/synthetic-hospital/benchmark_v1.3.db}" ${REVIEW2_PARTS:-R1w R3k}
fi
if [ "$STAGE" = r16eval ]; then  # CPU only: evaluate the committed round-16 outputs
  D="${LH_OUT:-$HOME/lh-disclosure-results}/${ORX_COMMIT:0:12}"; mkdir -p "$D"
  SHDB="${SH_DB:-$HOME/datasets/synthetic-hospital/benchmark_v1.3.db}"; PYE="$HOME/envs/lh-disclosure/bin/python"
  "$PYE" scripts/escalation_pattern.py reports/draft-retrieval/round16 "$SHDB"
  "$PYE" scripts/round16_eval.py reports/draft-retrieval/round16 "$SHDB"
  cp reports/draft-retrieval/round16/round16-eval.json reports/draft-retrieval/round16/escalation-pattern.json "$D/"
  exit 0
fi
if [ "$STAGE" = evalround ]; then  # CPU only: scripts/round${ROUND}_eval.py on committed reports/draft-retrieval/round${ROUND}
  D="${LH_OUT:-$HOME/lh-disclosure-results}/${ORX_COMMIT:0:12}"; mkdir -p "$D"; R="reports/draft-retrieval/round${ROUND:?}"
  "$HOME/envs/lh-disclosure/bin/python" "scripts/round${ROUND}_eval.py" "$R" "${SH_DB:-$HOME/datasets/synthetic-hospital/benchmark_v1.3.db}"
  cp "$R/round${ROUND}-eval.json" "$D/"
  exit 0
fi
if [ "$STAGE" = presidio ]; then  # CPU only; own Python 3.12 env (spaCy does not support the main env's Python),
  # built on node-local /scratch from wheels on the login node (/share1 is not mounted here; Ada's internet is slow)
  W=/scratch/$USER/presidio-wheels V=/scratch/$USER/envs/presidio-$(date +%s)
  mkdir -p "$W"
  rsync -a -e "ssh -i $HOME/.ssh/id_ed25519_mesh -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new" \
    "${ADA_LOGIN:-172.16.0.7}:/share1/vikeshkansal/presidio-wheels/" "$W/"
  UV_CACHE_DIR=/scratch/$USER/uv-cache "$HOME/.local/bin/uv" venv -q --python 3.12 "$V"
  UV_CACHE_DIR=/scratch/$USER/uv-cache VIRTUAL_ENV="$V" "$HOME/.local/bin/uv" pip install -q --offline --no-index --find-links "$W" \
    numpy presidio-analyzer presidio-anonymizer en_core_web_lg
  exec "$V/bin/python" scripts/presidio_check.py "${SH_DB:-$HOME/datasets/synthetic-hospital/benchmark_v1.3.db}"
fi
# /share1 exists only on the Ada login node: copy shared models to this node's local /scratch (skipped if already there).
stage_model() {
  local shared=/share1/vikeshkansal/models/$1 dst=/scratch/$USER/models/$1
  if [ -f "$shared/config.json" ]; then echo "$shared"; return; fi
  mkdir -p "$dst"; df -h /scratch | tail -1 >&2
  rsync -a -e "ssh -i $HOME/.ssh/id_ed25519_mesh -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new" \
    "${ADA_LOGIN:-172.16.0.7}:$shared/" "$dst/" >&2  # login node on the cluster network; its public name routes through the campus gateway (stalled copies)
  echo "$1 staged to $dst ($(du -sh "$dst" | cut -f1))" >&2
  echo "$dst"
}
if [ "$STAGE" != conf ]; then export CLOUD_MODEL="$(stage_model Qwen3.5-9B)"; fi  # conf uses only the local model
if [ -n "${LOCAL_SHARED:-}" ]; then export LOCAL_MODEL="$(stage_model "$LOCAL_SHARED")"; fi
for m in "${LOCAL_MODEL:-$HOME/models/Qwen3.5-4B}" ${CLOUD_MODEL:+"$CLOUD_MODEL"}; do
  test -f "$m/config.json" || { echo "missing model at $m" >&2; exit 2; }
done
PY="$HOME/envs/lh-disclosure/bin/python"
if [ "${NSHARD:-1}" -gt 1 ]; then  # one model copy per GPU group, then a merge pass
  IFS=, read -ra devs <<< "${CUDA_VISIBLE_DEVICES:?Slurm did not set CUDA_VISIBLE_DEVICES}"  # nvidia-smi can list GPUs the job does not own
  per=$((${#devs[@]} / NSHARD)); pids=()
  [ "$per" -ge 1 ] || { echo "need at least $NSHARD GPUs, got ${#devs[@]}" >&2; exit 2; }
  for k in $(seq 0 $((NSHARD - 1))); do
    sub=$(IFS=,; echo "${devs[*]:$((k * per)):$per}")
    CUDA_VISIBLE_DEVICES="$sub" SHARD="$k/$NSHARD" "$PY" scripts/draft_retrieval.py "$STAGE" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
fi
exec "$PY" scripts/draft_retrieval.py "$STAGE"

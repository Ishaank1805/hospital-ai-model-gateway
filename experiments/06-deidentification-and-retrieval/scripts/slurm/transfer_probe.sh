#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_XET=1
.venv/bin/python - <<'PY'
import time,requests
from huggingface_hub import get_hf_file_metadata,hf_hub_url
meta=get_hf_file_metadata(hf_hub_url('convaiinnovations/laya','model.safetensors',revision='7b928d828b7b0e022f929d9bd2e44165aa270148'))
print('expected_bytes',meta.size,'sha256',meta.etag,flush=True)
start=time.monotonic()
try:
 r=requests.get(meta.location,headers={'Range':'bytes=1048576-2097151'},stream=True,timeout=(15,30))
 print('status',r.status_code,'range',r.headers.get('Content-Range'),flush=True)
 if r.status_code==206:
  size=sum(len(c) for c in r.iter_content(262144))
  print('received',size,'seconds',time.monotonic()-start,flush=True)
 r.close()
except Exception as e:print('probe_error_type',type(e).__name__,flush=True)
PY

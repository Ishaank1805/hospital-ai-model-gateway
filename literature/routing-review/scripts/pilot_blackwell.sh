#!/usr/bin/env bash
# Specialist pilot on the Blackwell host (docs/pilot_prereg.md): the five MediPhi experts and the merged MediPhi-Instruct, one GPU only (GPU 0 by default; GPU 1 is in use by another user).
# Disk holds one expert at a time: the laptop (~/stage/drive_bw.sh) pushes an expert only when no weights are on
# disk; this script starts it (both question orders after one load), deletes the weights once they are on the GPU,
# and moves on. At most two experts share the GPU at once.
# Runs as main.sh from ~/w; answers in ~/w/answers. SMOKE=1: first expert only, 100 questions per order, kept on disk.
set -u
cd ~/w
export CUDA_VISIBLE_DEVICES=${GPU:-0} VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0 PATH="$HOME/w/.e2/bin:$PATH"  # vLLM JIT needs the env's ninja
cp pilot_answer.py main.py
EXPERTS="m1:microsoft/MediPhi-PubMed m2:microsoft/MediPhi-Clinical m3:microsoft/MediPhi-MedWiki m4:microsoft/MediPhi-Guidelines m5:microsoft/MediPhi-MedCode m6:microsoft/MediPhi-Instruct"
[ "${SMOKE:-}" = 1 ] && EXPERTS="m1:microsoft/MediPhi-PubMed"
for pair in $EXPERTS; do
  d=${pair%%:*}; repo=${pair#*:}
  if [ "${SMOKE:-}" != 1 ] && [ -f answers/${d}_s1.jsonl ] && [ -f answers/${d}_s2.jsonl ]; then continue; fi
  until [ -f m/$d.ok ]; do sleep 20; done  # pushed by the laptop driver
  while [ "$(pgrep -u "$USER" -fc 'python -u main.py')" -ge 2 ]; do sleep 30; done
  if [ "${SMOKE:-}" = 1 ]; then
    MODEL=m/$d TAG=$d ORDER_SEEDS=1,2 LIMIT=100 OUT=smoke GPU_UTIL=0.45 .e2/bin/python -u main.py > log/${d}_smoke.log 2>&1
    echo "smoke done: $d"; exit 0
  fi
  rm -f m/$d.loaded
  MODEL=m/$d TAG=$d ORDER_SEEDS=1,2 GPU_UTIL=0.45 LOADED_FLAG=m/$d.loaded nohup .e2/bin/python -u main.py > log/$d.log 2>&1 &
  pid=$!
  # weights are on the GPU once vLLM logs 'Model loading took'; delete them then to keep the shared disk free
  until grep -q 'Model loading took' log/$d.log 2>/dev/null || [ -f m/$d.loaded ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  rm -f m/$d/*.safetensors
  until [ -f m/$d.loaded ] || ! kill -0 $pid 2>/dev/null; do sleep 10; done
  if [ -f m/$d.loaded ]; then echo "loaded: $d"; else echo "failed before load: $d (see log/$d.log)"; fi
done
wait
echo ALL-DONE

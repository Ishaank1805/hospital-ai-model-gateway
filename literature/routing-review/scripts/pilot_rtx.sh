#!/usr/bin/env bash
# Specialist pilot on the RTX 4090 host (docs/pilot_prereg.md), run from /data/vikesh/p. One GPU, used by one job
# at a time. Stages, each waiting for its inputs (pushed by the laptop):
#   1. Kev-9B routes LLMRouterBench's MedQA test questions (lrb/cards.json)      -> lrb/kev.jsonl
#   2. MediPhi m4, m5 (moved here from Blackwell, whose shared disk filled up), merged MediPhi (m6) and
#      UltraMedical (m7) answer every question twice                              -> answers/m{4..7}_s{1,2}.jsonl
#   3. Kev-9B routes the MIRAGE test questions with the 7-model cards (cards.json) -> kev_mediphi.jsonl
set -u
cd /data/vikesh/p
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0 PATH="/data/vikesh/w/.e2/bin:$PATH"  # vLLM JIT needs the env's ninja
cp pilot_answer.py main.py
PY=/data/vikesh/w/.e2/bin/python  # the pinned vLLM env (kevenv adds Kev's packages to a copy of it)
wait_for() { until [ -f "$1" ]; do sleep 30; done; }
# never share the GPU: wait until no process at all is using it
gpu_free() { until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done; }
kev_up() {
  (cd kev && HF_HOME=/data/vikesh/p/.hf HF_HUB_OFFLINE=1 nohup ../kevenv/bin/python -m kev.serve --run /data/vikesh/p/m/kev9b \
     --port 8009 --device cuda > ../log/kev_serve.log 2>&1 &)
  sleep 30  # let the forked shell exec into python before checking that the server is alive
  until curl -s -o /dev/null -w '%{http_code}' localhost:8009/v1/systemone -H 'content-type: application/json' \
        -d '{"state":"ping","model":"kev-latest","questions":{"q":{"type":"noul","instructions":"Is this a test?"}}}' | grep -q 200; do
    pgrep -u "$USER" -f '[k]ev.serve' > /dev/null || { echo "kev server died"; tail -20 log/kev_serve.log; return 1; }
    sleep 15
  done
  echo "kev up"
}
kev_down() { pkill -u "$USER" -f '[k]ev.serve'; sleep 10; }

if [ ! -f lrb/kev.done ]; then
  wait_for m/kev9b.ok; wait_for m/qwen9b.ok; gpu_free
  kev_up && kevenv/bin/python pilot_kev.py lrb/questions.jsonl lrb/cards.json lrb/kev.jsonl 8009 test > log/kev_lrb.log 2>&1 && touch lrb/kev.done
  kev_down; echo "stage 1 done"
fi
for d in m4 m5 m6 m7; do
  [ -f answers/${d}_s1.jsonl ] && [ -f answers/${d}_s2.jsonl ] && continue
  wait_for m/$d.ok; gpu_free
  # smoke test first: 100 questions; stop if more than 10% are unparsed or truncated
  MODEL=m/$d TAG=$d ORDER_SEEDS=1 LIMIT=100 OUT=smoke GPU_UTIL=0.85 $PY -u main.py > log/${d}_smoke.log 2>&1
  bad=$($PY -c "import json;r=[json.loads(l) for l in open('smoke/${d}_s1.jsonl')];print(sum(x['choice'] is None for x in r))" 2>/dev/null || echo 100)
  [ "$bad" -le 10 ] || { echo "smoke failed for $d: $bad/100 unparsed"; exit 1; }
  echo "smoke ok: $d ($bad/100 unparsed)"
  MODEL=m/$d TAG=$d ORDER_SEEDS=1,2 GPU_UTIL=0.85 $PY -u main.py > log/$d.log 2>&1
  echo "answers done: $d"
done
echo "stage 2 done"
if [ ! -f kev_mediphi.done ]; then
  wait_for cards.json; gpu_free
  kev_up && kevenv/bin/python pilot_kev.py questions.jsonl cards.json kev_mediphi.jsonl 8009 test > log/kev_mediphi.log 2>&1 && touch kev_mediphi.done
  kev_down; echo "stage 3 done"
fi
echo ALL-DONE

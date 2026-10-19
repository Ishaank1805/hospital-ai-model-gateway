#!/usr/bin/env bash
# Builds the two RAG venvs from packages installed locally (faster link) with
#   uv pip install --target rag/envN --python-platform x86_64-manylinux_2_35 --python-version 3.N -r scripts/rag_lock_*.txt
# and pushed into rag/. The installed trees are moved into fresh venvs' site-packages:
#   .e1  Python 3.10 + pyserini 0.22.1 (the version MedRAG pins; last release on Java 11), --no-deps, for BM25
#   .e2  Python 3.13 (already managed by uv on the host) + vLLM + python-liquid for Qwen
set -euo pipefail
UV=${UV:-$HOME/.local/bin/uv}
for n in 1:3.10 2:3.13; do
  e=.e${n%%:*}; py=${n##*:}
  [ -d rag/env${n%%:*} ] || continue
  rm -rf "$e" && "$UV" venv -q -p "$py" "$e"
  sp=$(echo "$e"/lib/python*/site-packages)
  find rag/env${n%%:*} -mindepth 1 -maxdepth 1 -exec mv -t "$sp" {} + && rmdir rag/env${n%%:*}  # move, not copy: no second copy on the shared disk
done
# Laya training reuses .e2's torch/transformers: rag/envx holds only laya, Laya-Finetune and ollama, installed with
#   uv pip install --target rag/envx --python-platform x86_64-manylinux_2_35 --python-version 3.13 --no-deps -r scripts/rag_requirements_laya.txt
if [ -d rag/envx ]; then cp -a rag/envx/. .e2/lib/python3.13/site-packages/ && rm -rf rag/envx; fi
PYTHONPATH=src .e1/bin/python -c 'from clinical_gateway.rag import MedTextBM25; MedTextBM25("rag"); print("e1 ok")'
.e2/bin/python -c 'import vllm, liquid; print("e2 ok", vllm.__version__)'

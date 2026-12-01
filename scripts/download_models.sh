#!/usr/bin/env bash
# Download the models used in this project from the Hugging Face Hub.
#   bash scripts/download_models.sh core   # models for the gateway and the main privacy results
#   bash scripts/download_models.sh all    # also the model-scale, selector and routing studies
# Models are written to $MODELS_DIR (default: ./models/<name>). Gated models (Llama, Gemma) need
# `hf auth login` with an account that has accepted their licences.
set -euo pipefail
MODELS_DIR="${MODELS_DIR:-$(pwd)/models}"
command -v hf >/dev/null || pip install -q "huggingface_hub[cli]>=0.34"

get() {  # get <repo> [revision]
  local repo=$1 rev=${2:-main}
  echo "==> $repo ($rev)"
  hf download "$repo" --revision "$rev" --local-dir "$MODELS_DIR/${repo#*/}"
}

# Gateway: local and external model (revisions pinned as in the experiments)
get Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc
get Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a
# Second attacker family (audit reliability, round 27)
get microsoft/MediPhi-Instruct

if [ "${1:-core}" = all ]; then
  # Model-scale and context studies (experiments/03, experiments/07)
  for m in Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct \
           Qwen2.5-14B-Instruct Qwen2.5-14B-Instruct-AWQ Qwen2.5-32B-Instruct-AWQ; do get "Qwen/$m"; done
  get Qwen/Qwen3.5-4B
  for m in Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct; do get "meta-llama/$m"; done
  for m in gemma-3-1b-it gemma-3-4b-it gemma-3-12b-it; do get "google/$m"; done
  # Evidence selector and mention linking (experiments/04, experiments/05)
  get microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract
  get cambridgeltl/SapBERT-from-PubMedBERT-fulltext
  # Routing pools (experiments/07)
  get microsoft/MediPhi-MedWiki
fi
echo "Models are in $MODELS_DIR"

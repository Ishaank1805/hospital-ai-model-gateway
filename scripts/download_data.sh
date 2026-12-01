#!/usr/bin/env bash
# Download the datasets used in this project at the revisions the experiments were run on.
#   bash scripts/download_data.sh
# Files are written to $DATA_DIR (default: ./data). All datasets are synthetic or fictional patients.
set -euo pipefail
DATA_DIR="${DATA_DIR:-$(pwd)/data}"
mkdir -p "$DATA_DIR"/{longhealth,synthetic-hospital,asclepius,medqa,mirage,pubmedqa}

echo "==> LongHealth v5 (20 fictional patients, 400 questions)"
curl -fsSL -o "$DATA_DIR/longhealth/benchmark_v5.json" \
  https://raw.githubusercontent.com/kbressem/LongHealth/479922279ce8fa528fe2cd87d854c6a2f8365d21/data/benchmark_v5.json

echo "==> Synthetic Hospital v1.3 (1,268 synthetic patients; registry used by the re-identification attacks)"
if [ ! -d "$DATA_DIR/synthetic-hospital/repo" ]; then
  git clone -q https://github.com/sparkcpark/synthetic_hospital.git "$DATA_DIR/synthetic-hospital/repo"
fi
git -C "$DATA_DIR/synthetic-hospital/repo" checkout -q 911f34c4
cp "$DATA_DIR/synthetic-hospital/repo/benchmark_v1.3.db" "$DATA_DIR/synthetic-hospital/"

echo "==> Asclepius synthetic clinical notes"
command -v hf >/dev/null || pip install -q "huggingface_hub[cli]>=0.34"
hf download starmpcc/Asclepius-Synthetic-Clinical-Notes --repo-type dataset \
  --revision 52af6897eb1bf275a8937ae54bf42da381fe9421 --local-dir "$DATA_DIR/asclepius"

echo "==> MedQA (USMLE, 4 options)"
curl -fsSL -o "$DATA_DIR/medqa/phrases_no_exclude_test.jsonl" \
  https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18/phrases_no_exclude_test.jsonl

echo "==> MIRAGE"
curl -fsSL -o "$DATA_DIR/mirage/benchmark.json" https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json

echo "==> PubMedQA (labelled set)"
curl -fsSL -o "$DATA_DIR/pubmedqa/ori_pqal.json" https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json

cat <<MSG
Done. Set these before running experiments:
  export LH_DATA=$DATA_DIR/longhealth/benchmark_v5.json
  export SH_DB=$DATA_DIR/synthetic-hospital/benchmark_v1.3.db
MedMCQA, BioASQ and MedCTA are loaded by the scripts that use them (see each folder's README); BioASQ requires
registration at https://participants-area.bioasq.org/datasets/.
MSG

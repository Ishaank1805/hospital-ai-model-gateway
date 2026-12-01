#!/usr/bin/env bash
# The scripts in experiments/02-patient-level-privacy-and-generalised-evidence read data and earlier outputs from
# fixed locations under ~/tah (the layout of the cluster they were run on). This script recreates that layout with
# symbolic links, so every script runs unchanged. It only creates links under ~/tah; it never overwrites files.
#   DATA_DIR=./data bash scripts/setup_paths.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$(cd "${DATA_DIR:-$ROOT/data}" && pwd)"
EXP="$ROOT/experiments/02-patient-level-privacy-and-generalised-evidence"
T="$HOME/tah"
link() { mkdir -p "$(dirname "$2")"; [ -e "$2" ] || ln -s "$1" "$2"; }

link "$DATA_DIR/longhealth/benchmark_v5.json"            "$T/datasets/longhealth/benchmark_v5.json"
link "$DATA_DIR/synthetic-hospital/benchmark_v1.3.db"    "$T/datasets/synthetic-hospital/v1.3/benchmark_v1.3.db"
# Earlier runs' outputs that later analyses read (e.g. end2end.jsonl, ga-eval.jsonl)
shopt -s nullglob
for d in "$EXP"/saved-outputs/*/; do
  id=$(basename "$d")
  link "$d" "$T/engine/runs/$id/repo/disclosure_pilot"
done
echo "Linked data and $(ls -d "$EXP"/saved-outputs/*/ 2>/dev/null | wc -l) saved run outputs under $T"

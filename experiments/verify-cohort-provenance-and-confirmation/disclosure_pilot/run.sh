#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
database="$HOME/tah/datasets/synthetic-hospital/911f34c4ac65a508543c4b3b90c373a0cd16534d/benchmark_v1.3.db"
python3 -u confirmation_preflight.py "$database"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -u local_lookup.py

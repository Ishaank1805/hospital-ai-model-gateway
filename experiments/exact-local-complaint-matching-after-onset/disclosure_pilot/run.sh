#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"$HOME/tah/.venv-crossed/bin/python" -u onset_exact.py

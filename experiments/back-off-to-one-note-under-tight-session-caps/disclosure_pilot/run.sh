#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"$HOME/tah/.venv-crossed/bin/python" -u session.py

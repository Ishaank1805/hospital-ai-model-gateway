#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"$HOME/tah/.venv-crossed/bin/python" -u sh_onset_synonyms.py

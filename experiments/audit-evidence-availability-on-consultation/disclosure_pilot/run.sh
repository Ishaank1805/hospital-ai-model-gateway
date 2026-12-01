#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -u audit_consult.py

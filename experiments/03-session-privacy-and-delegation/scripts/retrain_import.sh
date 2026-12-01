#!/usr/bin/env bash
# Retraining setup (docs/prereg_retrain_wide.md). Copies, byte for byte, the original training code
# (experiments/train_selector.py and the src/selector package it imports) to ported/ishaan_fb933ed/train/,
# and the original training and validation sets to data/ for the "narrow" control. Records hashes in
# ported/PROVENANCE.md. Run once from anywhere in the repo, then commit the result.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

ISHAAN_COMMIT=fb933ed79ef6607c817cf48ae8698aafbd4f78f8
if ! git cat-file -e "${ISHAAN_COMMIT}^{commit}" 2>/dev/null; then git fetch origin ishaan; fi

T=ported/ishaan_fb933ed/train
mkdir -p "$T/experiments" "$T/src/selector" data
rows=""
copy() {  # source-path destination
  if [ -e "$2" ]; then echo "$2 exists; not overwriting" >&2; exit 1; fi
  git show "$ISHAAN_COMMIT:$1" > "$2"
  rows+="| \`$2\` | \`${ISHAAN_COMMIT:0:7}:$1\` | \`$(sha256sum "$2" | cut -d' ' -f1)\` |"$'\n'
}
copy experiments/train_selector.py "$T/experiments/train_selector.py"
copy src/__init__.py "$T/src/__init__.py"
copy src/selector/__init__.py "$T/src/selector/__init__.py"
copy src/selector/dataset.py "$T/src/selector/dataset.py"
copy src/selector/model.py "$T/src/selector/model.py"
copy data/selector_train.jsonl data/selector_train.jsonl
copy data/selector_val.jsonl data/selector_val.jsonl

check() {  # file expected-sha
  actual=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$actual" != "$2" ]; then echo "$1 has SHA-256 $actual, expected $2" >&2; exit 1; fi
}
check data/selector_train.jsonl 52bf44bdedbde718ad760daa9a7b77131cad345ca764658184588a0b03c33b0b
check data/selector_val.jsonl 706e514d0fa00bee8ec6b04f09c843a50624d2169c43529fdc77defd20ec0fd4

{
  echo
  echo "## Added by scripts/retrain_import.sh (retraining)"
  echo
  echo "| File | Source | SHA-256 |"
  echo "|---|---|---|"
  printf '%s' "$rows"
} >> ported/PROVENANCE.md
echo "Imported the training code and the original training data. Next: commit, then build the wide sets."

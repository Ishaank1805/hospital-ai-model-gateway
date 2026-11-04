#!/usr/bin/env bash
# Direction 3 setup. Writes data/selector_used_patient_ids.txt: every patient id in any data file at
# ishaan@fb933ed (training, validation, test, hybrid and curated sets, pilots), so the calibration set
# can exclude anyone the selector was trained or tuned on. Also copies the original dataset preparation
# script to ported/ for reference. Run once from anywhere in the repo, then commit the result.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

ISHAAN_COMMIT=fb933ed79ef6607c817cf48ae8698aafbd4f78f8
if ! git cat-file -e "${ISHAAN_COMMIT}^{commit}" 2>/dev/null; then git fetch origin ishaan; fi

out=data/selector_used_patient_ids.txt
mkdir -p data ported/ishaan_fb933ed
files=$(git ls-tree -r --name-only "$ISHAAN_COMMIT" -- data | grep '\.jsonl$')
for f in $files; do git show "$ISHAAN_COMMIT:$f"; done | python3 -c '
import json, sys
ids = set()
for line in sys.stdin:
    line = line.strip()
    if line:
        rec = json.loads(line)
        if "patient_id" in rec:
            ids.add(str(rec["patient_id"]))
sys.stdout.write("\n".join(sorted(ids)) + "\n")
sys.stderr.write(f"{len(ids)} patient ids\n")
' > "$out"

git show "$ISHAAN_COMMIT:experiments/prepare_selector_dataset.py" > ported/ishaan_fb933ed/prepare_selector_dataset.py

{
  echo
  echo "## Added by scripts/calib_import.sh (Direction 3)"
  echo
  echo "| File | Source | SHA-256 |"
  echo "|---|---|---|"
  echo "| \`$out\` | patient ids from every \`data/*.jsonl\` at \`${ISHAAN_COMMIT:0:7}\` ($(echo $files | wc -w) files) | \`$(sha256sum "$out" | cut -d' ' -f1)\` |"
  echo "| \`ported/ishaan_fb933ed/prepare_selector_dataset.py\` | \`${ISHAAN_COMMIT:0:7}:experiments/prepare_selector_dataset.py\` | \`$(sha256sum ported/ishaan_fb933ed/prepare_selector_dataset.py | cut -d' ' -f1)\` |"
} >> ported/PROVENANCE.md
echo "Wrote $out. Next: build the calibration set with scripts/calib_build_set.py, then commit."

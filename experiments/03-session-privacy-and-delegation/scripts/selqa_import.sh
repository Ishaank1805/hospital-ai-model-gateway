#!/usr/bin/env bash
# Copy, byte for byte, the files the selqa300 experiment needs from earlier branches, and record where
# each came from in ported/PROVENANCE.md. Run once from anywhere in the repo, then commit the result.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

ISHAAN_COMMIT=fb933ed79ef6607c817cf48ae8698aafbd4f78f8   # head of origin/ishaan
ANIVARTH_SHORT=6060835                                   # head of origin/anivarth-laya-minimization
DATA_SHA256=96840ce02c138146631a37065486b80c083be789b3b3914cd064aa914a0f63a4

if ! git cat-file -e "${ISHAAN_COMMIT}^{commit}" 2>/dev/null; then git fetch origin ishaan; fi
if ! git rev-parse -q --verify "${ANIVARTH_SHORT}^{commit}" >/dev/null; then git fetch origin anivarth-laya-minimization; fi
ANIVARTH_COMMIT=$(git rev-parse --verify "${ANIVARTH_SHORT}^{commit}")

I=ported/ishaan_fb933ed
A=ported/anivarth_${ANIVARTH_SHORT}
mkdir -p "$I" "$A" data
rows=""
copy() {  # commit source-path destination
  git show "$1:$2" > "$3"
  rows+="| \`$3\` | \`${1:0:7}:$2\` | \`$(sha256sum "$3" | cut -d' ' -f1)\` |"$'\n'
}

copy "$ISHAAN_COMMIT" src/selector/model.py                     "$I/selector_model.py"
copy "$ISHAAN_COMMIT" src/minimizer/section_extractor.py        "$I/section_extractor.py"
copy "$ISHAAN_COMMIT" checkpoints/task_selector/eval_metrics.json "$I/task_selector_eval_metrics.json"
copy "$ISHAAN_COMMIT" checkpoints/task_selector/config.json      "$I/task_selector_config.json"
copy "$ISHAAN_COMMIT" reports/downstream_qa_summary.json         "$I/downstream_qa_summary_n100.json"
copy "$ISHAAN_COMMIT" data/selector_test.jsonl                   data/selector_test.jsonl
copy "$ANIVARTH_COMMIT" reports/laya_tuned_test_full.json        "$A/laya_tuned_test_full.json"
copy "$ANIVARTH_COMMIT" reports/laya_base_test_full.json         "$A/laya_base_test_full.json"

actual=$(sha256sum data/selector_test.jsonl | cut -d' ' -f1)
if [ "$actual" != "$DATA_SHA256" ]; then
  echo "data/selector_test.jsonl has SHA-256 $actual, expected $DATA_SHA256" >&2
  exit 1
fi

cat > ported/PROVENANCE.md <<EOF
# Files copied from earlier branches

Copied byte for byte with \`git show\` by \`scripts/selqa_import.sh\` for the selqa300 experiment
(\`docs/prereg_selector_qa_300.md\`). Do not edit these; change the experiment's own code instead.

- ishaan: \`${ISHAAN_COMMIT}\`. The selector code and the QA summary are unchanged since \`ebcef30\`,
  the commit that wrote the 100-patient result.
- anivarth-laya-minimization: \`${ANIVARTH_COMMIT}\`

| File | Source | SHA-256 |
|---|---|---|
${rows}
EOF
echo "Imported $(printf '%s' "$rows" | grep -c '^|') files. Next: git add ported data/selector_test.jsonl && git commit"

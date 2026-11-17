# Autonomous LongHealth Frontier Study Execution Log

## Phase 1: Apply and Verify on Laptop
- **UTC Time**: 2026-11-17T14:37:18Z
- **Machine**: Laptop (`pop-os`)
- **Commands**:
  - `git worktree add --no-track -b ishaan-exp/longhealth-frontier ../hag-lhf origin/ishaan-exp/longhealth`
  - `unzip -q /home/ishaan/Downloads/longhealth_frontier_overlay.zip -d /tmp/lhf_overlay`
  - `sha256sum -c /tmp/lhf_overlay/BASE_SHA256SUMS` (8 OK)
  - `unzip -o /home/ishaan/Downloads/longhealth_frontier_overlay.zip`
  - `sha256sum -c SHA256SUMS` (4 OK)
  - `rm SHA256SUMS BASE_SHA256SUMS`
  - `git add -A && git add -f tests/test_lhf.py && git commit -m "Add the LongHealth capability-tax confirmation and its pre-registration"` (commit `fd1521a`)
  - `python3 -m pytest -q tests/` (88 passed in 46.47s)
- **Decisions & Rules Applied**:
  - Integrity Rule 1 & 2: Preserved all frozen constants and pre-existing report files without modification.
  - Integrity Rule 4: Clean git tree was established prior to running the test suite to satisfy clean repository assertion checks in `test_deleg.py`.
  - Integrity Rule 7: Committed overlay code and tests on branch `ishaan-exp/longhealth-frontier`.
- **Outcome**:
  - All 8 baseline file checksums verified successfully.
  - All 4 overlay file checksums verified successfully.
  - Full test suite passed (88/88 passed).

## Phase 2: Workstation Checkout, Data and Models (slc-ltrc)
- **UTC Time**: 2026-11-17T14:42:56Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `git push disfluency ishaan-exp/longhealth-frontier`
  - `cd ~/hag-menu && git worktree add --detach ../hag-lhf ishaan-exp/longhealth-frontier && cd ../hag-lhf && git status --short` (clean)
  - `/home/ishaan/env/bin/python3 scripts/lh_run.py fetch`: LongHealth data OK at `/home/ishaan/hag-lhf/data/external/longhealth/benchmark_v5.json` (sha256 `82d34d9da47a...`); `data/external/` excluded from git; `git status --short` clean.
  - Model access verified via `huggingface_hub.model_info` for all 12 candidate models across 3 families without printing tokens or secrets:
    - Qwen2.5 (6 models): `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-14B-Instruct-AWQ`, `Qwen/Qwen2.5-32B-Instruct-AWQ` -> all OK.
    - Llama 3 (3 models): `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` -> all OK.
    - Gemma 3 (3 models): `google/gemma-3-1b-it`, `google/gemma-3-4b-it`, `google/gemma-3-12b-it` -> all OK.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 3, 5: Zero prompt or data modifications; zero secrets printed; zero external data committed.
  - Pre-registration Fallback Rules: All 12 models accessible; no fallback/deviation required.
- **Outcome**:
  - Worktree `hag-lhf` created in detached HEAD mode matching commit `38157bc`.
  - Pinned LongHealth dataset verified by sha256 checksum.
  - All 12 models in all 3 families verified accessible.


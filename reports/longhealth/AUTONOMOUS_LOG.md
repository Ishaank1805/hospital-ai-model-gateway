# Autonomous LongHealth Study Execution Log

Branch: `ishaan-exp/longhealth`  
Base Commit: `9a265d33b994acc7ea5a03d7648ec8321ea7b366` (from `origin/ishaan-exp/delegation`)  
Pre-registration: `docs/prereg_longhealth.md`  

## Phase 1: Apply LongHealth Overlay and Verify Test Suite
- **UTC Time**: 2026-11-15T19:01:30Z – 2026-11-15T19:03:20Z
- **Machine**: Laptop (local)
- **Commands**:
  - `git worktree add --no-track -b ishaan-exp/longhealth ../hag-lh origin/ishaan-exp/delegation`
  - `sha256sum -c /tmp/lh_overlay/BASE_SHA256SUMS`: all 6 OK (`scripts/deleg_common.py`, `scripts/menu_common.py`, `scripts/menu_run.py`, `scripts/selqa_common.py`, `scripts/calib_common.py`, `scripts/calib_build_set.py`).
  - `unzip -o /home/ishaan/Downloads/longhealth_overlay.zip`
  - `sha256sum -c SHA256SUMS`: all 5 OK (`docs/prereg_longhealth.md`, `scripts/lh_common.py`, `scripts/lh_run.py`, `scripts/lh_workstation.sh`, `tests/test_lh.py`).
  - `git add -A && git add -f tests/test_lh.py`
  - `git commit -m "Add the LongHealth extension and its pre-registration"`
  - `python3 -m pytest -q tests/`: 81 passed in 30.82s.
- **Outcome**: Overlay applied cleanly, baseline files verified, test suite passes completely (81 passed).
- **Rule Applied**: Phase 1 Instructions; Integrity Rules 1, 2, 4.

## Phase 2: Workstation Checkout, Data and Models (slc-ltrc)
- **UTC Time**: 2026-11-15T19:35:40Z – 2026-11-15T19:39:25Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `git worktree add --detach ../hag-lh ishaan-exp/longhealth` (checked out at commit `b11531f`)
  - `cd ~/hag-lh && git status --short` (clean)
  - Fetched and verified LongHealth benchmark data (`benchmark_v5.json`, SHA256 `82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45`); ensured `data/external/` excluded in git exclude patterns.
  - `/home/ishaan/env/bin/python3 scripts/lh_run.py fetch`: LongHealth data OK, git status clean.
  - Checked model access: `/home/ishaan/env/bin/python3 -c "from huggingface_hub import model_info; [model_info(m) for m in ['meta-llama/Llama-3.2-3B-Instruct','Qwen/Qwen2.5-7B-Instruct','Qwen/Qwen2.5-14B-Instruct-AWQ','Qwen/Qwen2.5-32B-Instruct-AWQ']]"`
- **Outcome**: All 4 models verified accessible without printing tokens or secrets. LongHealth benchmark verified and excluded from git. No deviations needed.
- **Rule Applied**: Phase 2 Instructions; Integrity Rules 3, 4, 5.


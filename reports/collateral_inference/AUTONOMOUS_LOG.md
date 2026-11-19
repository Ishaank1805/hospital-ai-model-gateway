# Autonomous Collateral-Inference Gate Execution Log

## Phase 1: Apply (Laptop)
- **UTC Time**: 2026-11-19T09:22:29Z
- **Machine**: Laptop (`pop-os`)
- **Commands**:
  - `cd /home/ishaan/Downloads/kamineni-thc/hospital-ai-model-gateway && git fetch origin`
  - `git worktree add --no-track -b ishaan-exp/collateral-inference ../hag-ci origin/ishaan-exp/knowledge-dependence && cd ../hag-ci`
  - `unzip -q /home/ishaan/Downloads/collateral_inference_overlay.zip -d /tmp/ci_overlay`
  - `sha256sum -c /tmp/ci_overlay/BASE_SHA256SUMS` (10 OK)
  - `unzip -o /home/ishaan/Downloads/collateral_inference_overlay.zip`
  - `sha256sum -c SHA256SUMS` (4 OK)
  - `rm SHA256SUMS BASE_SHA256SUMS`
  - `git add -A && git add -f tests/test_ci.py && git commit -m "Add the collateral-inference gate experiment and its pre-registration"` (commit `668d444`)
  - `python3 -m pytest -q tests/` (101 passed in 63.85s)
  - `git push -u origin ishaan-exp/collateral-inference`
- **Decisions & Rules Applied**:
  - Integrity Rules 1 & 2: Preserved all base code, prompts, decoding rules, constants, and pre-existing reports (especially `reports/knowledge_dependence/20261118T183244Z-3ea40f3-full` and `reports/longhealth_frontier/20261117T184346Z-35e8fbc-full`) without alteration.
  - Integrity Rule 4: Clean git working tree established prior to running the test suite to satisfy clean repository assertion checks in `scripts/menu_run.py:require_clean` called by tests.
  - Integrity Rule 7: Branched `ishaan-exp/collateral-inference` from `origin/ishaan-exp/knowledge-dependence` and established remote tracking on `origin`.
- **Outcome**:
  - All 10 baseline checksums verified successfully.
  - All 4 overlay checksums verified successfully.
  - Full test suite passed (101 passed in 63.85s).
  - Branch committed and pushed to remote origin and workstation.

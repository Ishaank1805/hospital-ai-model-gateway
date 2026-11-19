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

## Phase 2: Workstation Checkout and Data (slc-ltrc)
- **UTC Time**: 2026-11-19T09:24:45Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`) and Laptop (`pop-os`)
- **Commands**:
  - `git push disfluency ishaan-exp/collateral-inference`
  - `cd ~/hag-menu && git worktree add --detach ../hag-ci ishaan-exp/collateral-inference && cd ../hag-ci && git status --short` (empty)
  - `/home/ishaan/env/bin/python3 scripts/lh_run.py fetch`: LongHealth data OK at `/home/ishaan/hag-ci/data/external/longhealth/benchmark_v5.json` (sha256 `82d34d9da47a...`); `data/external/` excluded from git; `git status --short` still empty.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 3, 5: Zero prompt or data modifications; zero secrets printed; zero external data committed.
  - Integrity Rule 7 / Workstation Sync: Pushed branch to workstation git repository from laptop. Checked out worktree `hag-ci` detached at `584ccf6`.
- **Outcome**:
  - Worktree `hag-ci` created in detached HEAD mode.
  - Pinned LongHealth dataset verified by sha256 checksum.
  - Clean working tree verified (`git status --short` empty).

## Phase 3: Run (slc-ltrc)
- **UTC Time**: 2026-11-19T10:01:27Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`) and Laptop (`pop-os`)
- **Commands**:
  - `/home/ishaan/env/bin/python3 scripts/ci_run.py init --kd-run reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
  - Manifest created: RUN_DIR `reports/collateral_inference/20261119T100127Z-95cad9d-full`
  - Pairs initialized: **1,983 pairs from 400 source questions** (400 items).
  - Readers registered: `qwen2.5-1.5b`, `qwen2.5-7b`, `qwen2.5-32b-awq`.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3, 5: `KD_RUN` (`reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`) and underlying `FRONTIER_RUN` (`reports/longhealth_frontier/20261117T184346Z-35e8fbc-full`) accessed strictly read-only. Confirmed `git status` clean outside `reports/`. Zero external clinical text committed or logged.
  - Pre-Registration Hypotheses (H1 & H2): Initialized full pair structure with 5 withheld targets per source question and matched cross-patient placebos.

### Operational Event: Waiting for Concurrent User GPU Job & Telemetry Initialization
- **UTC Time**: 2026-11-19T10:11:54Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: Concurrent workstation user `ekansh` running `python scripts/rq3_gate_controls.py --model unsloth/gemma-3-12b-pt` (PID 1275124) utilizing 26,568 MiB VRAM.
- **Action Taken**:
  - In strict compliance with OPERATIONAL AUTONOMY guidelines ("waiting for other users' GPU jobs"), initialized automated wait watchdog `/tmp/wait_and_run_ci.sh` (PID 1290142) monitoring `/proc/1275124` and `nvidia-smi` memory availability (< 2,000 MiB) before launching `ci_workstation.sh`.
  - Started dedicated continuous VRAM telemetry logger `/tmp/ci_vram_logger.py` (PID 1290011) logging to `/tmp/ci_vram.log`.
- **Decisions & Rules Applied**:
  - Operational Autonomy: Waiting for other users' GPU jobs; zero interference with concurrent workloads; automatic launch upon hardware availability.

### Stage 1 Checkpoint: Reader 1 (qwen2.5-1.5b) Complete & Early Check
- **UTC Time**: 2026-11-19T13:26:16Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `python3 scripts/ci_run.py answer --run-dir reports/collateral_inference/20261119T100127Z-95cad9d-full --reader qwen2.5-1.5b --batch-size 8`
- **Answers Generated**: 3,966 / 3,966 answers across real and placebo conditions.
- **Early Check (Prefix Fidelity)**:
  - Answers containing "The correct answer is": **3,966 / 3,966 (100.00%)**.
- **Outcome**: `answers/qwen2.5-1.5b/shard-0-of-1.jsonl` written and validated.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Zero alterations to benchmark prompts, decoders, or data; aggregate numbers only; zero clinical text logged or committed.
  - Phase 3 Protocol: Verified `git status` clean outside `reports/` (nothing under `data/`); committed and pushed `RUN_DIR` after the first reader.

### Stage 2 Checkpoint: Reader 2 (qwen2.5-7b) Complete
- **UTC Time**: 2026-11-19T14:25:20Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `python3 scripts/ci_run.py answer --run-dir reports/collateral_inference/20261119T100127Z-95cad9d-full --reader qwen2.5-7b --batch-size 4`
- **Answers Generated**: 3,966 / 3,966 answers across real and placebo conditions.
- **Outcome**: `answers/qwen2.5-7b/shard-0-of-1.jsonl` written and validated.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Zero alterations to prompts, options, or data; aggregate numbers only; zero clinical text logged or committed.
  - Phase 3 Protocol: Verified `git status` clean outside `reports/` (nothing under `data/`); committed and pushed `RUN_DIR` after reader completion.






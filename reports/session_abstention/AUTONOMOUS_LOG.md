# Autonomous Session-Accumulation and Abstention Gate Execution Log

## Phase 1: Apply (Laptop)
- **UTC Time**: 2026-11-19T20:44:11Z
- **Machine**: Laptop (`pop-os`)
- **Commands**:
  - `cd /home/ishaan/Downloads/kamineni-thc/hospital-ai-model-gateway && git fetch origin`
  - `git worktree add --no-track -b ishaan-exp/session-abstention ../hag-sa origin/ishaan-exp/collateral-inference && cd ../hag-sa`
  - `unzip -q /home/ishaan/Downloads/session_abstention_overlay.zip -d /tmp/sa_overlay`
  - `sha256sum -c /tmp/sa_overlay/BASE_SHA256SUMS` (11 OK)
  - `unzip -o /home/ishaan/Downloads/session_abstention_overlay.zip`
  - `sha256sum -c SHA256SUMS` (4 OK)
  - `rm SHA256SUMS BASE_SHA256SUMS`
  - `git add -A && git add -f tests/test_sa.py && git commit -m "Add the session-accumulation and abstention gate experiment and its pre-registration"` (commit `7ef007f`)
  - `python3 -m pytest -q tests/` (107 passed in 59.90s)
  - `git push -u origin ishaan-exp/session-abstention`
- **Decisions & Rules Applied**:
  - Integrity Rules 1 & 2: Preserved all benchmark definitions, prompts, options (including abstention option F), decoding settings, batch sizes (fixed at 1), items, policies, metrics, decision rules, and all pre-existing reports.
  - Integrity Rule 4: Clean git working tree established prior to running the test suite to satisfy clean repository assertions. Full test suite passing (107 passed in 59.90s).
  - Integrity Rule 7: Branched `ishaan-exp/session-abstention` from `origin/ishaan-exp/collateral-inference` and established remote tracking on `origin` and `disfluency`.
- **Outcome**:
  - All 11 baseline checksums verified successfully.
  - All 4 overlay checksums verified successfully.
  - Full test suite passed (107 passed in 59.90s).
  - Branch committed and pushed to remote origin and workstation.

## Phase 2: Workstation Checkout and Data (slc-ltrc)
- **UTC Time**: 2026-11-19T20:47:00Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`) and Laptop (`pop-os`)
- **Commands**:
  - `git push disfluency ishaan-exp/session-abstention`
  - `cd ~/hag-menu && git worktree add --detach ../hag-sa ishaan-exp/session-abstention && cd ../hag-sa && git status --short` (empty)
  - `/home/ishaan/env/bin/python3 scripts/lh_run.py fetch`: LongHealth data OK at `/home/ishaan/hag-sa/data/external/longhealth/benchmark_v5.json` (sha256 `82d34d9da47a...`); `data/external/` excluded from git; `git status --short` still empty.
  - HuggingFace access confirmation: confirmed `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, and `Qwen/Qwen2.5-32B-Instruct-AWQ` via `huggingface_hub.model_info` without exposing secrets.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 3, 5: Zero prompt or data modifications; zero secrets printed; zero external data committed.
  - Integrity Rule 7 / Workstation Sync: Pushed branch to workstation git repository from laptop. Checked out worktree `hag-sa` detached at `df81ebc`.
- **Outcome**:
  - Worktree `hag-sa` created in detached HEAD mode.
  - Pinned LongHealth dataset verified by sha256 checksum.
  - Model access verified for all 3 readers.
  - Clean working tree verified (`git status --short` empty).

## Phase 3: Run (slc-ltrc)
- **UTC Time**: 2026-11-19T20:53:50Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`) and Laptop (`pop-os`)
- **Command**: `/home/ishaan/env/bin/python3 scripts/sa_run.py init`
- **Manifest Created**: RUN_DIR `reports/session_abstention/20261119T205349Z-ab913a5-full`
- **Initialization Counts**:
  - Items initialized: **400**
  - Evidence not located: **0**
  - Answer text still present after cutting: **0**
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Pre-registered benchmark prompts and items preserved; aggregate counts only; zero clinical text logged or committed. Verified `git status` clean outside `reports/` (nothing under `data/`).
  - Pre-Registration Part B protocol: Initialized full set of 400 questions with intact answerable and evidence/answer-stripped unanswerable records; 0 evidence missing, 0 answer text leaks after cutting.

### Operational Event: Waiting for Concurrent User GPU Job & Telemetry Initialization
- **UTC Time**: 2026-11-19T20:55:33Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: Concurrent workstation user `ekansh` running `python scripts/run_paths.py --model meta-llama/Meta-Llama-3-8B ...` (PID 1468603) utilizing 21,286 MiB VRAM.
- **Action Taken**:
  - In strict compliance with OPERATIONAL AUTONOMY guidelines ("waiting for other users' GPU jobs"), initialized automated wait watchdog `/tmp/wait_and_run_sa.sh` (PID 1483672) monitoring `/proc/1468603` and `nvidia-smi` memory availability (< 2,000 MiB) before launching `sa_workstation.sh`.
  - Started dedicated continuous VRAM telemetry logger `/tmp/sa_vram_logger.py` logging to `/tmp/sa_vram.log`.
- **Decisions & Rules Applied**:
  - Operational Autonomy: Waiting for other users' GPU jobs; zero interference with concurrent workloads; automatic launch upon hardware availability.

### Stage 1 Checkpoint: Reader 1 (qwen2.5-3b) Complete & Early Check
- **UTC Time**: 2026-11-19T21:47:26Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `python3 scripts/sa_run.py answer --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full --reader qwen2.5-3b`
  - `python3 scripts/sa_run.py repro --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full --reader qwen2.5-3b`
- **Answers Generated**: 800 / 800 answers across answerable and unanswerable conditions.
- **Early Check (Prefix Fidelity)**:
  - Answers containing "The correct answer is": **800 / 800 (100.00%)**.
- **Reproducibility Check**:
  - Exact match on 100 seeded evaluation prompts: **100 / 100 (100.00%)**.
- **Outcome**: `answers/qwen2.5-3b/shard-0-of-1.jsonl` and `repro/qwen2.5-3b/shard-0-of-1.jsonl` written and validated.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Zero alterations to benchmark prompts, decoders, or data; aggregate numbers only; zero clinical text logged or committed.
  - Phase 3 Protocol: Verified `git status` clean outside `reports/` (nothing under `data/`); committed and pushed `RUN_DIR` after reader completion.

### Operational Event: Concurrent User GPU Job Contention & Automated Resume Watchdog
- **UTC Time**: 2026-11-19T21:55:35Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: Concurrent workstation user `ekansh` (PID 1487547, running `head_routes.py --model Qwen/Qwen2.5-7B`) utilized 16.98 GiB VRAM during the initial launch of Reader 2 (`qwen2.5-7b`), causing CUDA OOM on forward pass (tried to allocate 454 MiB with only 444 MiB free).
- **Action Taken**:
  - In strict compliance with OPERATIONAL AUTONOMY guidelines ("waiting for other users' GPU jobs", "resuming"), initialized automated resume watchdog `/tmp/wait_and_run_sa.sh` (PID 1507650) monitoring PID 1487547 and GPU memory availability (< 2,000 MiB) to resume `sa_workstation.sh` cleanly.
- **Decisions & Rules Applied**:
  - Operational Autonomy: Waiting for other users' GPU jobs; resuming; batch size stays 1; documents never truncated.

### Operational Event: Secondary GPU Contention & Supervisor Deployment
- **UTC Time**: 2026-11-20T00:52:20Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: Concurrent user `ekansh` initiated a follow-up analysis job (`head_specificity.py --model Qwen/Qwen2.5-7B`, PID 1566664) utilizing 16.60 GiB VRAM.
- **Action Taken**:
  - Deployed continuous background process supervisor `/tmp/sa_supervisor.sh` (PID 1570720) to monitor GPU memory headroom and automatically resume `sa_workstation.sh` cleanly upon process completion.
  - Reader 1 verification finished, and Reader 2 (`qwen2.5-7b`) items rebuild completed as PID 1566664 exited, allowing 7B to allocate VRAM (17.47 GiB) without disruption.
- **Decisions & Rules Applied**:
  - Operational Autonomy: Waiting for other users' GPU jobs; autonomous supervisor management; zero truncation.

### Stage 2 Checkpoint: Reader 2 (qwen2.5-7b) Complete & Validation
- **UTC Time**: 2026-11-20T01:35:26Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `python3 scripts/sa_run.py answer --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full --reader qwen2.5-7b`
  - `python3 scripts/sa_run.py repro --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full --reader qwen2.5-7b`
- **Answers Generated**: 800 / 800 answers across answerable and unanswerable conditions.
- **Early Check (Prefix Fidelity)**:
  - Answers containing "The correct answer is": **800 / 800 (100.00%)**.
- **Reproducibility Check**:
  - Exact match on 100 seeded evaluation prompts: **100 / 100 (100.00%)**.
- **Outcome**: `answers/qwen2.5-7b/shard-0-of-1.jsonl` and `repro/qwen2.5-7b/shard-0-of-1.jsonl` written and validated.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Zero alterations to benchmark prompts, decoders, or data; aggregate numbers only; zero clinical text logged or committed.
  - Phase 3 Protocol: Verified `git status` clean outside `reports/` (nothing under `data/`); committed and pushed `RUN_DIR` after reader completion.

### Stage 3 Checkpoint: Reader 3 (qwen2.5-32b-awq) Complete & Validation
- **UTC Time**: 2026-11-20T03:59:33Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `python3 scripts/sa_run.py answer --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full --reader qwen2.5-32b-awq`
  - `python3 scripts/sa_run.py repro --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full --reader qwen2.5-32b-awq`
- **Answers Generated**: 800 / 800 answers across answerable and unanswerable conditions.
- **Prefix Fidelity**:
  - Answers containing "The correct answer is": **800 / 800 (100.00%)**.
- **Reproducibility Check**:
  - Exact match on 100 seeded evaluation prompts: **100 / 100 (100.00%)**.
- **Hardware Profile**:
  - Peak VRAM allocated: 25,508 MiB (24.91 GiB) out of 32,623 MiB (7.65 GiB headroom).
- **Outcome**: `answers/qwen2.5-32b-awq/shard-0-of-1.jsonl` and `repro/qwen2.5-32b-awq/shard-0-of-1.jsonl` written and validated.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Zero alterations to benchmark prompts, decoders, or data; aggregate numbers only; zero clinical text logged or committed.
  - Phase 3 Protocol: Verified `git status` clean outside `reports/` (nothing under `data/`); committed and pushed `RUN_DIR` after reader completion.

### Stage 4: Automated Analysis & Gate Result
- **UTC Time**: 2026-11-20T04:05:01Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `python3 scripts/sa_run.py analyze --run-dir reports/session_abstention/20261119T205349Z-ab913a5-full`
- **Outputs**: `analysis.json` and `analysis.md` written and verified.
- **Gate Result Line**: `**Gate: ACCUMULATION PAPER** (accumulation: ACCUMULATES; useful abstention readers: none)`
- **Part A Findings (Accumulation)**:
  - Policy `cut0.3` at k = 10 questions achieves **84.6% (83.3% to 85.9%)** clinical word coverage (threshold 50%), saturating to 92.1% at k = 20 (92.8% sentences). Verdict: **ACCUMULATES**.
- **Part B Findings (Abstention Gate)**:
  - `qwen2.5-3b`: TPR 69.8%, FPR 56.8% (over-abstains, FPR > 10%). Verdict: **NOT USEFUL**.
  - `qwen2.5-7b`: TPR 12.5%, FPR 2.0% (under-abstains, TPR < 60%). Verdict: **NOT USEFUL**.
  - `qwen2.5-32b-awq`: TPR 22.0%, FPR 3.0% (under-abstains, TPR < 60%). Verdict: **NOT USEFUL**.
- **Pre-Registration Predictions Alignment**:
  - Part A (ACCUMULATES): **MET**.
  - Part B (32B USEFUL): **NOT MET** (TPR 22.0% < 60%; under-abstains on stripped clinical records).
  - Part B (3B NOT USEFUL): **MET** (FPR 56.8% > 10%; severe over-abstention on answerable records).
- **Execution Telemetry**:
  - Total GPU execution hours: **3.28 GPU hours** across all 3 readers (800 answers + 100 repro each = 2,700 total generations).
  - Peak memory for 32B reader: **25,508 MiB (24.91 GiB)**.
  - Rerun exact-match rate: **100.0% for all three readers**.
- **Decisions & Rules Applied**:
  - Integrity Rule 6: Pre-registration deviations section checked and confirmed zero deviations prior to analysis commit (`91d71db`).
  - Binding Pre-registration Decision Rules: ACCUMULATES and no reader USEFUL -> Decision: **ACCUMULATION PAPER**.



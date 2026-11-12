# Autonomous Delegation Study Execution Log

Branch: `ishaan-exp/delegation`  
Base Commit: `12c11da9b9164e9f03c99414c3135b0f1e4192d5` (from `origin/ishaan-exp/menu`)  
Pre-registration: `docs/prereg_delegation.md`  

## Phase 1: Apply Delegation Overlay and Verify Test Suite
- **UTC Time**: 2026-11-12T14:40:00Z
- **Machine**: Laptop (local)
- **Commands**:
  - `git worktree add --no-track -b ishaan-exp/delegation ../hag-deleg origin/ishaan-exp/menu`
  - `sha256sum -c /tmp/deleg_overlay/BASE_SHA256SUMS`: all 5 OK.
  - `unzip -o /home/ishaan/Downloads/delegation_overlay.zip`
  - `sha256sum -c SHA256SUMS`: all 5 OK (`docs/prereg_delegation.md`, `scripts/deleg_common.py`, `scripts/deleg_run.py`, `scripts/deleg_workstation.sh`, `tests/test_deleg.py`).
  - `python3 -m pytest -q tests/`: 73 passed.
- **Outcome**: Overlay applied cleanly, all baseline hashes verified, test suite passes completely.
- **Rule Applied**: Phase 1 of Autonomous Instructions.

## Phase 2: Workstation Checkout and Model Access Check
- **UTC Time**: 2026-11-12T14:58:50Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `git worktree add --detach ../hag-deleg ishaan-exp/delegation`
  - `cd ~/hag-deleg && git status --short`: clean (empty)
  - `/home/ishaan/env/bin/python3 -c "from huggingface_hub import model_info; [model_info(m) for m in ['meta-llama/Llama-3.2-3B-Instruct','Qwen/Qwen2.5-7B-Instruct','Qwen/Qwen2.5-14B-Instruct','Qwen/Qwen2.5-32B-Instruct-AWQ']]"`
- **Outcome**: Worktree checked out cleanly at commit 23e5e99. All 4 required models (`meta-llama/Llama-3.2-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-14B-Instruct`, `Qwen/Qwen2.5-32B-Instruct-AWQ`) verified accessible without token printing. No deviations required.
- **Rule Applied**: Phase 2 of Autonomous Instructions.

## Phase 3: Smoke Test (Workstation, Real Models, Tiny)
- **UTC Time**: 2026-11-12T14:59:27Z – 2026-11-12T18:09:32Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `/home/ishaan/env/bin/python3 scripts/deleg_run.py init --menu-run reports/menu/20261108T112528Z-e7453cc-full --calibration 2 --test 2 --out-root /tmp/deleg_smoke`
  - Initial run: `RUN_DIR=/tmp/deleg_smoke/20261112T145927Z-a1cbca9-full PY=/home/ishaan/env/bin/python3 BATCH_SIZE=1 bash scripts/deleg_workstation.sh`
  - Encountered CUDA OOM during 14B model initialization due to external process PID 3263122 (`python scripts/das_rq2.py`) occupying 25.2 GB VRAM on GPU 0.
  - Decision: Waited autonomously (Operational Autonomy: Waiting) until GPU 0 was freed by external jobs.
  - Resumed: `RUN_DIR=/tmp/deleg_smoke/20261112T145927Z-a1cbca9-full PY=/home/ishaan/env/bin/python3 BATCH_SIZE=8 bash scripts/deleg_workstation.sh`
  - All stages completed: `p0_local`, `p3_rewrite`, `p4_plan` (7B, 14B, 32B-AWQ), `p4_execute` (7B, 14B, 32B-AWQ), `p3_answer` (7B, 14B, 32B-AWQ), `p4_aggregate` (7B, 14B, 32B-AWQ).
  - Analysis ran cleanly without traceback; produced `/tmp/deleg_smoke/20261112T145927Z-a1cbca9-full/analysis.md`.
- **Inspection of P4 Plans**:
  - Read three P4 plans for each remote model (`qwen2.5-7b`, `qwen2.5-14b`, `qwen2.5-32b-awq`) from `stages/p4_plan/<remote>/shard-0-of-1.jsonl`.
  - Examined plans:
    - `qwen2.5-7b` (item `test:107361`): Questions on specific reported symptoms, presence of lesions/warts on exam, and prior medication history.
    - `qwen2.5-14b` (item `test:107361`): Questions on symptoms noted in record, mention of vision issues, and symptom duration.
    - `qwen2.5-32b-awq` (item `test:107361`): Questions on initial symptoms, neurological symptoms, and gastrointestinal symptoms.
    - Similar clinically structured, sensible sub-questions observed for items `calibration:62914` (therapy dosage, adverse reactions, pre/post treatment findings) and `test:54830` (presenting symptoms, diagnostic tests ordered, diagnostic results).
  - Assessment: All decomposed plans represent sensible, targeted clinical diagnostic questions appropriate for execution by the local model.
- **Outcome**: Phase 3 smoke test completely verified and passed. Smoke run remains strictly in `/tmp` and is not committed.
- **Rule Applied**: Phase 3 of Autonomous Instructions; Operational Autonomy (Waiting, Batch Size).

## Phase 4: Full Delegation Study Run
- **UTC Time**: 2026-11-12T18:12:17Z – 2026-11-12T20:46:05Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `/home/ishaan/env/bin/python3 scripts/deleg_run.py init --menu-run reports/menu/20261108T112528Z-e7453cc-full`
    - Output `RUN_DIR`: `reports/delegation/20261112T181217Z-75b2523-full` (2,000 items: 300 calibration + 200 test per category).
  - Committed initial run manifest and parameters: commit `c89c21a` (`Initialize the delegation run`).
  - Executed workstation runner: `RUN_DIR=reports/delegation/20261112T181217Z-75b2523-full PY=/home/ishaan/env/bin/python3 bash scripts/deleg_workstation.sh`
  - Checkpoint commits and pushes after each cloud model:
    - `qwen2.5-7b` stages completed: commit `d3f344a` (`Save stages for qwen2.5-7b`).
    - `qwen2.5-14b` stages completed: commit `a870d37` (`Save stages for qwen2.5-14b`).
    - `qwen2.5-32b-awq` stages + final analysis completed: commit `d0ebb0b` (`Delegation study results`).
  - Push sync executed per Rule 7 and workstation synchronization.
- **Stages Executed**:
  - `p0_local [llama3.2-3b]`: 2,000 / 2,000 items.
  - `p3_rewrite [llama3.2-3b]`: 2,000 / 2,000 items.
  - `p4_plan [qwen2.5-7b, 14b, 32b-awq]`: 2,000 / 2,000 items per model.
  - `p4_execute [llama3.2-3b]`: 4,924 answers for 7B; 5,954 answers for 14B; 5,727 answers for 32B-AWQ.
  - `p3_answer [qwen2.5-7b, 14b, 32b-awq]`: 2,000 / 2,000 items per model.
  - `p4_aggregate [qwen2.5-7b, 14b, 32b-awq]`: 2,000 / 2,000 items per model.
  - `analysis.py`: generated `analysis.json` and `analysis.md` without errors or tracebacks.
- **Outcome**: Full study run completed cleanly with valid manifest and complete results across all 2,000 patient cases.
- **Rule Applied**: Phase 4 of Autonomous Instructions; Operational Autonomy (Checkpointing, Push Sync).



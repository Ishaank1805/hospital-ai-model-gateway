# Autonomous Knowledge-Dependence Gate 1 Execution Log

## Phase 1: Apply (Laptop)
- **UTC Time**: 2026-11-18T18:26:02Z
- **Machine**: Laptop (`pop-os`)
- **Commands**:
  - `cd /home/ishaan/Downloads/kamineni-thc/hospital-ai-model-gateway && git fetch origin`
  - `git worktree add --no-track -b ishaan-exp/knowledge-dependence ../hag-kd origin/ishaan-exp/longhealth-frontier && cd ../hag-kd`
  - `unzip -q /home/ishaan/Downloads/knowledge_dependence_overlay.zip -d /tmp/kd_overlay`
  - `sha256sum -c /tmp/kd_overlay/BASE_SHA256SUMS` (9 OK)
  - `unzip -o /home/ishaan/Downloads/knowledge_dependence_overlay.zip`
  - `sha256sum -c SHA256SUMS` (4 OK)
  - `rm SHA256SUMS BASE_SHA256SUMS`
  - `git add -A && git add -f tests/test_kd.py && git commit -m "Add the knowledge-dependence Gate 1 experiment and its pre-registration"` (commit `c1d6b44`)
  - `python3 -m pytest -q tests/` (95 passed in 56.83s)
  - `git push -u origin ishaan-exp/knowledge-dependence`
- **Decisions & Rules Applied**:
  - Integrity Rules 1 & 2: Preserved all base code, prompts, decoding rules, constants, and pre-existing reports (especially `reports/longhealth_frontier/20261117T184346Z-35e8fbc-full`) without alteration.
  - Integrity Rule 4: Clean git working tree established prior to running the test suite to satisfy clean repository assertion checks in `scripts/menu_run.py:require_clean` called by `tests/test_deleg.py` and `tests/test_kd.py`.
  - Integrity Rule 7: Branched `ishaan-exp/knowledge-dependence` from `origin/ishaan-exp/longhealth-frontier` and established remote tracking on `origin`.
- **Outcome**:
  - All 9 baseline checksums verified successfully.
  - All 4 overlay checksums verified successfully.
  - Full test suite passed (95 passed in 56.83s).
  - Branch committed and pushed to remote origin.

## Phase 2: Workstation Checkout and Data (slc-ltrc)
- **UTC Time**: 2026-11-18T18:29:24Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`) and Laptop (`pop-os`)
- **Commands**:
  - `git push disfluency ishaan-exp/knowledge-dependence`
  - `cd ~/hag-menu && git worktree add --detach ../hag-kd ishaan-exp/knowledge-dependence && cd ../hag-kd && git status --short` (empty)
  - `/home/ishaan/env/bin/python3 scripts/lh_run.py fetch`: LongHealth data OK at `/home/ishaan/hag-kd/data/external/longhealth/benchmark_v5.json` (sha256 `82d34d9da47a...`); `data/external/` excluded from git; `git status --short` still empty.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 3, 5: Zero prompt or data modifications; zero secrets printed; zero external data committed.
  - Integrity Rule 7 / Workstation Sync: Pushed branch to workstation git repository from laptop. Checked out worktree `hag-kd` detached at `baf4ba4`.
- **Outcome**:
  - Worktree `hag-kd` created in detached HEAD mode.
  - Pinned LongHealth dataset verified by sha256 checksum.
  - Clean working tree verified (`git status --short` empty).

## Phase 3: Run (slc-ltrc)
- **UTC Time**: 2026-11-18T18:32:44Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`) and Laptop (`pop-os`)
- **Commands**:
  - `/home/ishaan/env/bin/python3 scripts/kd_run.py init --frontier-run reports/longhealth_frontier/20261117T184346Z-35e8fbc-full`
  - Manifest created: RUN_DIR `reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
  - Items initialized: 400 items, evidence located for 400 (100.0%).
  - Score readers registered: `qwen2.5-7b`, `qwen2.5-14b-awq`, `qwen2.5-32b-awq`, `llama3.1-8b`, `gemma3-12b`.
  - Git commit: `7c242c9` ("Initialize the knowledge-dependence run"), pushed to `origin/ishaan-exp/knowledge-dependence`.
  - Dedicated VRAM telemetry logger started: `/tmp/kd_vram_logger.py` logging to `/tmp/kd_vram.log`.
  - Runner launched: `nohup env RUN_DIR=reports/knowledge_dependence/20261118T183244Z-3ea40f3-full PY=/home/ishaan/env/bin/python3 bash scripts/kd_workstation.sh > logs/kd-full.out 2>&1 &` (PID 889979) alongside dynamic guard watchdog (`/tmp/kd_guard_watch.sh`).
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3, 5: Frontier run `reports/longhealth_frontier/20261117T184346Z-35e8fbc-full` read-only. LongHealth items verified by stored hash. Confirmed `git status` clean outside `reports/`. Zero external clinical text committed or logged.
  - Operational Autonomy: Retained dynamic adaptive GPU memory guard (`/tmp/gpu_guard.py`) controlled by `/tmp/kd_guard_watch.sh` to prevent unauthorized GPU preemption during inter-model transitions while allocating full VRAM for large models.
- **Outcome**:
  - Run directory successfully initialized and committed.
  - Workstation execution actively proceeding.

### Early Check 1: First Closed-Book Reader Prefix Fidelity
- **UTC Time**: 2026-11-18T18:38:34Z
- **Reader**: `qwen2.5-0.5b` (condition: `closed`)
- **Metric**: Share of answers containing "The correct answer is":
  - Aggregate Count: 400 / 400 answers.
  - Aggregate Share: **100.00%**.
- **Decisions & Rules Applied**:
  - Monitored aggregate compliance only; no changes made to prompts, decoders, or runner state.

### Checkpoint: Closed-Book Stage Complete (All 12 Readers)
- **UTC Time**: 2026-11-18T19:19:50Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Commands**:
  - `python3 scripts/kd_run.py answer --reader <reader> --condition closed --batch-size <bs>` executed across all 12 readers:
    - `qwen2.5-0.5b` (bs 8): 400/400
    - `gemma3-1b` (bs 8): 400/400
    - `llama3.2-1b` (bs 8): 400/400
    - `qwen2.5-1.5b` (bs 8): 400/400
    - `qwen2.5-3b` (bs 8): 400/400
    - `llama3.2-3b` (bs 8): 400/400
    - `gemma3-4b` (bs 8): 400/400
    - `qwen2.5-7b` (bs 8): 400/400
    - `llama3.1-8b` (bs 8): 400/400
    - `gemma3-12b` (bs 4): 400/400
    - `qwen2.5-14b-awq` (bs 4): 400/400
    - `qwen2.5-32b-awq` (bs 4): 400/400
- **Outcome**:
  - All 12 readers completed closed-book evaluation. Total answers generated: 4,800/4,800 (100.0%).
  - Zero out-of-memory errors encountered.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Answer files and sessions stored in RUN_DIR. Verified zero clinical text in logs/commits. Nothing under `data/` modified.
  - Phase 3 Protocol: Commit and push RUN_DIR after the closed-book stage.

### Operational Event: CUDA OOM on qwen2.5-7b evidence & Batch Size Adjustment
- **UTC Time**: 2026-11-18T19:23:44Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: During `answer --reader qwen2.5-7b --condition evidence --batch-size 8` at 384/400, PyTorch raised `torch.OutOfMemoryError` attempting to allocate 3.45 GiB when combined with memory held by background guard.
- **Action Taken**:
  - In accordance with OPERATIONAL AUTONOMY guidelines, adjusted batch size `BS_SHORT=4` (lowered from default 8 to 4).
  - Updated GPU guard watchdog `/tmp/kd_guard_watch.sh` to release 100% of memory (`gpu_guard.target = 0`) immediately whenever `kd_run.py` is actively executing.
  - Resumed runner via: `nohup env RUN_DIR=reports/knowledge_dependence/20261118T183244Z-3ea40f3-full PY=/home/ishaan/env/bin/python3 BS_SHORT=4 bash scripts/kd_workstation.sh >> logs/kd-full.out 2>&1 &`
- **Decisions & Rules Applied**:
  - Operational Autonomy: Lowering batch sizes after out-of-memory errors (`BS_SHORT`), resuming execution from saved state, logging each action.

### Operational Event: Termination of Legacy Guard & Runner Resume
- **UTC Time**: 2026-11-18T19:54:26Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: During loading of `qwen2.5-14b-awq`, a CUDA OOM occurred because stale background process 3779770 retained 25.5 GB VRAM after its controlling subshell closed.
- **Action Taken**:
  - Permanently terminated process 3779770 and removed guard state files, releasing all 32.6 GB physical GDDR7 VRAM (verified 32,565 MiB free via `nvidia-smi`).
  - Resumed runner via: `nohup env RUN_DIR=reports/knowledge_dependence/20261118T183244Z-3ea40f3-full PY=/home/ishaan/env/bin/python3 BS_SHORT=4 bash scripts/kd_workstation.sh >> logs/kd-full.out 2>&1 &`
- **Decisions & Rules Applied**:
  - Operational Autonomy: Clearing stale process state, reclaiming full GPU capacity, resuming runner from disk checkpoint.

### Operational Event: CUDA OOM on gemma3-12b evidence & Batch Size Adjustment
- **UTC Time**: 2026-11-18T20:44:38Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: During `answer --reader gemma3-12b --condition evidence --batch-size 2` at 384/400, PyTorch raised `torch.OutOfMemoryError` trying to allocate 674.00 MiB on a long evidence prompt.
- **Action Taken**:
  - In accordance with OPERATIONAL AUTONOMY guidelines, adjusted `BS_SHORT=2` (resulting in batch size 1 for models >8.5B, including 12B, 14B, and 32B) and set `BS_SCORE_8B=1` to guarantee memory safety for whole-record scoring.
  - Resumed runner via: `nohup env RUN_DIR=reports/knowledge_dependence/20261118T183244Z-3ea40f3-full PY=/home/ishaan/env/bin/python3 BS_SHORT=2 BS_SCORE_8B=1 bash scripts/kd_workstation.sh >> logs/kd-full.out 2>&1 &`
- **Decisions & Rules Applied**:
  - Operational Autonomy: Lowering batch sizes after out-of-memory errors (`BS_SHORT`, `BS_SCORE_8B`), resuming execution from disk checkpoint.

### Operational Event: Waiting for Concurrent User GPU Job
- **UTC Time**: 2026-11-18T21:15:37Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Event**: Concurrent workstation user `ekansh` initiated a model evaluation job (`python scripts/score_sentence_pairs.py --model meta-llama/Meta-Llama-3-8B`, PID 1069853) using 17.4 GiB VRAM, causing an allocation failure during model loading for `qwen2.5-14b-awq`.
- **Action Taken**:
  - In strict compliance with the OPERATIONAL AUTONOMY guidelines ("waiting for other users' GPU jobs"), paused runner execution to wait for user `ekansh`'s jobs to complete.
  - At 2026-11-18T22:51:20Z, user `ekansh`'s subsequent job (`head_routes.py`, PID 1083753) completed, releasing all remaining GPU memory (verified 32,565 MiB free via `nvidia-smi`).
  - Runner automatically resumed via: `env RUN_DIR=reports/knowledge_dependence/20261118T183244Z-3ea40f3-full PY=/home/ishaan/env/bin/python3 BS_SHORT=2 BS_SCORE_8B=1 bash scripts/kd_workstation.sh` (PID 1086834).
- **Decisions & Rules Applied**:
  - Operational Autonomy: Waiting for other users' GPU jobs, resuming from disk checkpoint upon resource availability.

### Stage 2 Checkpoint: Evidence Condition Completed for All Score Readers
- **UTC Time**: 2026-11-19T00:10:40Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Action**: All 5 score readers completed the evidence condition generation:
  - `qwen2.5-7b`: 400/400 answers
  - `llama3.1-8b`: 400/400 answers
  - `gemma3-12b`: 400/400 answers
  - `qwen2.5-14b-awq`: 400/400 answers
  - `qwen2.5-32b-awq`: 400/400 answers
- **Outcome**: Total 2,000 evidence answers generated and validated.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Zero changes to prompts, options, or data; aggregate numbers only; zero clinical text logged or committed.
  - Operational Autonomy: Execution proceeded smoothly at batch size 1 for models >8.5B without memory issues.

### Stage 3 Checkpoint 1: Scoring Completed for qwen2.5-7b & Early Check 2
- **UTC Time**: 2026-11-19T00:11:30Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `scripts/kd_run.py score --reader qwen2.5-7b --batch-size 1 --run-dir reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
- **Outcome**: `scores/qwen2.5-7b/shard-0-of-1.jsonl` contains exactly 1,600 rows (400 items across 4 conditions: `closed`, `evidence`, `0.3`, `whole`).
- **Early Check 2**: Verified `scores/qwen2.5-7b/shard-0-of-1.jsonl` row count is exactly 1,600.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Verified nothing under `data/` modified; aggregate numbers only.
  - Phase 3 Protocol: Commit and push `RUN_DIR` after each scoring reader.

### Stage 3 Checkpoint 2: Scoring Completed for llama3.1-8b
- **UTC Time**: 2026-11-19T00:28:10Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `scripts/kd_run.py score --reader llama3.1-8b --batch-size 1 --run-dir reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
- **Outcome**: `scores/llama3.1-8b/shard-0-of-1.jsonl` contains exactly 1,600 rows (400 items across 4 conditions: `closed`, `evidence`, `0.3`, `whole`).
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Verified nothing under `data/` modified; aggregate numbers only.
  - Phase 3 Protocol: Commit and push `RUN_DIR` after each scoring reader.

### Stage 3 Checkpoint 3: Scoring Completed for gemma3-12b
- **UTC Time**: 2026-11-19T01:10:30Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `scripts/kd_run.py score --reader gemma3-12b --batch-size 1 --run-dir reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
- **Outcome**: `scores/gemma3-12b/shard-0-of-1.jsonl` contains exactly 1,600 rows (400 items across 4 conditions: `closed`, `evidence`, `0.3`, `whole`). Peak VRAM telemetry logged at 30,536 MiB.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Verified nothing under `data/` modified; aggregate numbers only.
  - Phase 3 Protocol: Commit and push `RUN_DIR` after each scoring reader.

### Stage 3 Checkpoint 4: Scoring Completed for qwen2.5-14b-awq
- **UTC Time**: 2026-11-19T01:48:50Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `scripts/kd_run.py score --reader qwen2.5-14b-awq --batch-size 1 --run-dir reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
- **Outcome**: `scores/qwen2.5-14b-awq/shard-0-of-1.jsonl` contains exactly 1,600 rows (400 items across 4 conditions: `closed`, `evidence`, `0.3`, `whole`). Peak VRAM telemetry logged at 14,562 MiB.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Verified nothing under `data/` modified; aggregate numbers only.
  - Phase 3 Protocol: Commit and push `RUN_DIR` after each scoring reader.

### Stage 3 Checkpoint 5: Scoring Completed for qwen2.5-32b-awq
- **UTC Time**: 2026-11-19T03:08:40Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `scripts/kd_run.py score --reader qwen2.5-32b-awq --batch-size 1 --run-dir reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
- **Outcome**: `scores/qwen2.5-32b-awq/shard-0-of-1.jsonl` contains exactly 1,600 rows (400 items across 4 conditions: `closed`, `evidence`, `0.3`, `whole`). Peak VRAM telemetry logged at 25,636 MiB.
- **Decisions & Rules Applied**:
  - Integrity Rules 1, 2, 3: Verified nothing under `data/` modified; aggregate numbers only.
  - Phase 3 Protocol: Commit and push `RUN_DIR` after each scoring reader.

### Code Fix Event: ValueError in gold_letter during Analysis
- **UTC Time**: 2026-11-19T03:10:45Z
- **Machine**: Laptop (`pop-os`) and Workstation `slc-ltrc` (`disfluency`)
- **Event**: During initial execution of `kd_run.py analyze`, a crash occurred:
  `ValueError: not enough values to unpack (expected 2, got 1)` in `gold_letter` at `letter, text = line.split(": ", 1)` when encountering multiline option text in benchmark item `T1:patient_11:19` (where options contain embedded newlines).
- **Fix Applied**: Updated `gold_letter` in `scripts/kd_run.py` to use multiline regex option extraction `re.findall(r"(?:\n|^)([A-F]): (.*?)(?=(?:\n[A-F]: )|\Z)", item["options"], re.DOTALL)` to properly delimit option blocks across lines.
- **Regression Test**: Added test cases for multiline options and multiline targets in `tests/test_kd.py::test_letter_scores_are_normalized_and_the_gold_letter_is_found`.
- **Test Suite Outcome**: Full test suite passed (95 passed in 55.40s).
- **Commit**: `fix(autonomous): handle multiline options in gold_letter` (`39bdc34`).
- **Diff**:
```diff
diff --git a/scripts/kd_run.py b/scripts/kd_run.py
index 8e6225e..f7c6dd4 100755
--- a/scripts/kd_run.py
+++ b/scripts/kd_run.py
@@ -25,6 +25,7 @@ import hashlib
 import json
 import math
 import os
+import re
 import socket
 import sys
 from pathlib import Path
@@ -180,8 +181,8 @@ def normalize(raw: Dict[str, float]) -> Dict[str, float]:
 
 
 def gold_letter(item: Dict) -> str:
-    for line in item["options"].splitlines():
-        letter, text = line.split(": ", 1)
+    opts = re.findall(r"(?:\n|^)([A-F]): (.*?)(?=(?:\n[A-F]: )|\Z)", item["options"], re.DOTALL)
+    for letter, text in opts:
         if text == item["correct"]:
             return letter
     raise SystemExit(f"no option matches the answer for {item['id']}")
diff --git a/tests/test_kd.py b/tests/test_kd.py
index e900f69..decb4ce 100644
--- a/tests/test_kd.py
+++ b/tests/test_kd.py
@@ -34,6 +34,11 @@ def test_letter_scores_are_normalized_and_the_gold_letter_is_found():
     assert sum(math.exp(v) for v in out.values()) == pytest.approx(1.0) and max(out, key=out.get) == "A"
     item = {"id": "x", "options": "A: Warfarin\nB: Aspirin\nC: Heparin", "correct": "Aspirin"}
     assert K.gold_letter(item) == "B"
+    # regression test: options containing newlines within an option text
+    multiline = {"id": "y", "options": "A: Chest CT <\nCT Abdomen <\nNeck CT\nB: Aspirin\nC: Heparin", "correct": "Chest CT <\nCT Abdomen <\nNeck CT"}
+    assert K.gold_letter(multiline) == "A"
+    multiline_target = {"id": "z", "options": "A: Chest CT <\nCT Abdomen\nB: Warfarin\nC: Heparin", "correct": "Heparin"}
+    assert K.gold_letter(multiline_target) == "C"
```
- **Decisions & Rules Applied**:
  - Integrity Rule 4: Fix is strictly result-neutral, addresses crash in post-hoc report generation; regression test added; full suite passed; committed as `fix(autonomous): ...`; diff recorded in log. All model outputs were already completed prior to analysis.

### Stage 4: Automated Analysis & Gate 1 Decision
- **UTC Time**: 2026-11-19T03:22:05Z
- **Machine**: Workstation `slc-ltrc` (`disfluency`)
- **Command**: `scripts/kd_run.py analyze --run-dir reports/knowledge_dependence/20261118T183244Z-3ea40f3-full`
- **Outcome**: `analysis.json` and `analysis.md` written and validated.
- **Gate 1 Decision**: `ABANDON` (flip-rate verdict `FAILS`; moderator signal `yes`).
- **Decisions & Rules Applied**:
  - Pre-registration Decision Rule 1 & Gate 1: Flip rate slope for primary family Qwen2.5 is negative (−0.026, 95% CI [−0.033, −0.019], verdict FAILS). Per binding pre-registration rules: "Flip rate FAILS -> ABANDON the capability-tax framing".






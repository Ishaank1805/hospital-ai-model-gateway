# Provenance Report for 20261107T180225Z-5553d15-full

## 1. Commands, Commit, Node, and Conda Env for 14B and 32B-AWQ
- qwen2.5-14b:
  - Command:
    source ~/env/bin/activate && cd ~/hag-menu && mkdir -p logs && python3 scripts/menu_run.py answer --run-dir reports/menu/20261107T180225Z-5553d15-full --reader qwen2.5-14b --batch-size 8 --shard 0/1
  - Commit: 5553d15f9b9d4c39bf40a334c9edf35f3443a821 (branch ishaan-exp/menu)
  - Node: slc-ltrc (Blackwell workstation, GPU: NVIDIA RTX PRO 4500 Blackwell, 32GB)
  - Environment: Virtualenv at /home/ishaan/env (Python 3.12.3, PyTorch 2.11.0+cu128, Transformers 5.22.1)
- qwen2.5-32b-awq:
  - Command:
    source ~/env/bin/activate && cd ~/hag-menu && nohup python3 scripts/menu_run.py answer --run-dir reports/menu/20261107T180225Z-5553d15-full --reader qwen2.5-32b-awq --batch-size 8 --shard 0/1 > logs/menu-answer-qwen2.5-32b-awq.log 2>&1 & echo PID=$!
  - Commit: 5553d15f9b9d4c39bf40a334c9edf35f3443a821
  - Node: slc-ltrc
  - Environment: /home/ishaan/env with autoawq 0.2.9 via awq_loader_hook.py
- qwen2.5-7b:
  - Command:
    source ~/env/bin/activate && cd ~/hag-menu && nohup python3 scripts/menu_run.py answer --run-dir reports/menu/20261107T180225Z-5553d15-full --reader qwen2.5-7b --batch-size 16 --shard 0/1 > logs/menu-answer-qwen2.5-7b-blackwell.log 2>&1 & echo PID=$!
  - Commit: 5553d15f9b9d4c39bf40a334c9edf35f3443a821
  - Node: slc-ltrc

## 2. Package Installation Details
- Package: autoawq 0.2.9
- Where: Installed into /home/ishaan/env on workstation slc-ltrc
- When: 2026-11-08 00:00:54 IST (2026-11-08 00:00:54.433795829 +0530)
- No packages installed on Ada cluster.

## 3. Discrepancy in sessions.jsonl and readers/qwen2.5-7b.json
- sessions.jsonl was written locally by each machine during execution. The answers and readers directories were synced between nodes, but sessions.jsonl was not concatenated. The original workstation sessions are preserved in provenance/sessions-slc-ltrc.jsonl.
- readers/qwen2.5-7b.json was dated 07:55 because 7B completed on slc-ltrc at 07:55:15Z and was rsynced over Ada's earlier aborted run record.
- No answers or files were deleted or moved under reports/.

## 4. awq_loader_hook.py Activation
- Lives at /home/ishaan/env/lib/python3.12/site-packages/awq_loader_hook.py.
- Activated via /home/ishaan/env/lib/python3.12/site-packages/awq_loader.pth containing import awq_loader_hook.
- Was NOT generated with commit 262791c (all answers generated with commit 5553d15).

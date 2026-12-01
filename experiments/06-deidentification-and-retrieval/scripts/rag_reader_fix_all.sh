#!/usr/bin/env bash
# Full Qwen3.5-4B run for scripts/rag_reader_fix.py; finished conditions are skipped, so this resumes.
# Order: primary conditions (order 0), retrieval-ceiling and reranker conditions, primary again in a second
# question order, then the remaining secondary ones.
# Started through rag_remote.sh (shows as main.sh / main.py); settings come from the env file.
set -euo pipefail
cp src/scripts/rag_reader_fix.py main.py
P='cot_orig,bm25_k5_orig,cot_fix,bm25_k5_fix,shuf_k5_fix'
CONDS=$P,oracle_k5_fix,qopts_k5_fix,medcpt_k5_fix,antioracle_k5_fix,top50gold_k5_fix .e2/bin/python -u main.py
CONDS=$P ORDER_SEED=1 .e2/bin/python -u main.py
CONDS=bm25_k32_fix .e2/bin/python -u main.py
echo ALL-DONE

#!/usr/bin/env bash
# Run a RAG script on the shared GPU host without revealing what it is in process listings.
#   scripts/rag_remote.sh <script> [e1|e2] [VAR=value ...]   start <script> in the background as main.py / main.sh
#   scripts/rag_remote.sh wait                               block until the running job exits, then show its log tail
#   scripts/rag_remote.sh push                               copy local rag/ (data, models, wheels) to the host
#   scripts/rag_remote.sh fetch <path under DIR> <local dir>   copy a result back (keeps the relative path)
# Code is synced into a private (0700) directory; settings travel in an env file, not on the command line.
# Data lives in d/ with a private rag -> d symlink, so the scripts' rag/ paths work without naming it in rsync args.
set -euo pipefail
HOST=${RAG_HOST:-rtx}; DIR=${RAG_DIR:-/data/vikesh/w}
case "$1" in
wait) exec ssh "$HOST" "cd $DIR && while [ -e pid ] && kill -0 \$(cat pid) 2>/dev/null; do sleep 20; done; tail -n 40 o.log";;
push) ssh "$HOST" "mkdir -p $DIR/d && chmod 700 $DIR && ln -sfn d $DIR/rag"
      exec rsync -a --partial --info=progress2 --exclude .tmp/ --exclude 'env*/' rag/ "$HOST:$DIR/d/";;
fetch) mkdir -p "$3"; ssh "$HOST" "tar cf - -C $DIR $2" | tar xf - -C "$3"; exit;;
esac
script=$1; envname=${2:-e1}; shift $(( $# > 1 ? 2 : 1 ))
ssh "$HOST" "mkdir -p $DIR && chmod 700 $DIR && ! { [ -e $DIR/pid ] && kill -0 \$(cat $DIR/pid) 2>/dev/null; }" \
  || { echo "a job is still running on $HOST" >&2; exit 1; }
tar cf - clinical_gateway scripts tasks pyproject.toml | ssh "$HOST" "rm -rf $DIR/src && mkdir -p $DIR/src && tar xf - -C $DIR/src"  # tar, not rsync: works where rsync is missing
printf '%s\n' "PYTHONPATH=$DIR/src" "HF_HOME=$DIR/.hf" "JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64" "$@" | ssh "$HOST" "umask 077; cat > $DIR/.env"
case "$script" in
*.sh) main=main.sh; run="exec bash main.sh";;
*) main=main.py; run="exec .$envname/bin/python -u main.py";;
esac
ssh "$HOST" "cat > $DIR/$main" < "$script"
ssh "$HOST" "cd $DIR || exit 1; nohup bash -c 'set -a; . ./.env; set +a; $run' > o.log 2>&1 < /dev/null & echo \$! > $DIR/pid"
echo "started $script on $HOST (pid $(ssh "$HOST" cat $DIR/pid))"

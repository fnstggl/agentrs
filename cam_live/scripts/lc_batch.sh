#!/bin/bash
# LC batch runner: run every line of JOBS (lc_cycle.py arguments after "run") from a frozen code copy, P at a time.
#   lc_batch.sh CODE_DIR JOBS P [THREADS]
# CODE_DIR = runs/cam_live/lc/code_<sha>/cam_live (git archive of an LC commit). CPU only; no GPU lock is needed
# (the Ornith embeddings and prior come from lc_embed.py's cache).
C=$1; J=$2; P=${3:-6}; T=${4:-5}
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=$T LC_THREADS=$T
PY=/workspace/camlive/.venv_ornith/bin/python
grep -v '^#' "$J" | grep -v '^\s*$' | xargs -P "$P" -I{} bash -c \
  "out=\$(echo '{}' | sed -n 's/.*--out \([^ ]*\).*/\1/p'); mkdir -p \$out; \
   [ -f \$out/summary.json ] && exit 0; \
   PYTHONPATH=$C/src $PY $C/scripts/lc_cycle.py run {} > \$out/run.log 2>&1; echo \"\$(date -u +%H:%M:%S) rc=\$? \$out\""

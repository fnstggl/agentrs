#!/bin/bash
# EU job 2: full replay (experiential network trained with the agent's providers + consequence head), live stores
# held out by run, on one embedding cache. Usage: chain_replay_cache.sh CACHE TAG
cd /workspace/camlive/runs/cam_live/eu
PY=/workspace/camlive/.venv/bin/python
L="live_104208Z live_144554Z live_223555Z"
for T in live_223555Z live_104208Z live_144554Z; do
  TR=$(for n in $L; do [ $n != $T ] && echo -n "$n,"; done | sed 's/,$//')
  $PY scripts/eu_replay.py --train $TR --test $T --arms cq,cq_cut3,wm --epochs 8 --eval-at 2,4,6,8 --cache $1 \
    --out ornith/replay_$2_$T.json > ornith/replay_$2_$T.log 2>&1
  echo "$(date -u +%H:%M:%S) $2 $T rc=$?" >> ornith/replay.log
done

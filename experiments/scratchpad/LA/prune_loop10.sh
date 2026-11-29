#!/bin/bash
# delete the runtime checkpoints of finished objectives (a later objective exists, or the run ended) and all but the
# newest promoted checkpoint of every run under runs7; stores, registries and records are kept
R=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA/runs10
while true; do
  for run in /tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA/runs10/*_s[0-9]; do
    [ -d "$run" ] || continue
    objs=$(ls -d "$run"/obj?? 2>/dev/null | sort)
    last=$(echo "$objs" | tail -1)
    ended=0; [ -f "$run.json" ] && grep -q '"wall_s": [0-9]' "$run.json" && tail -c 300 "$run.json" | grep -q '"wall_s"' && ended=1
    for o in $objs; do
      if [ "$o" != "$last" ] || [ $ended = 1 ]; then [ -d "$o/checkpoints" ] && rm -rf "$o/checkpoints"; fi
    done
    p="$run/agent/learner/promoted"
    if [ -d "$p" ]; then
      old=$(ls -d "$p"/ckpt_* 2>/dev/null | sort | head -n -1)
      for c in $old; do rm -rf "$c"; done
    fi
  done
  sleep 120
done

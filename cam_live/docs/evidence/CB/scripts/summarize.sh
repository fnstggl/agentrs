#!/bin/bash
# remeasure every result with the worktree's measure definitions, then table + decision sources
R=/workspace/camlive/runs/cam_live/cb/gpu
E=/workspace/camlive/cam_live/docs/evidence/CB
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
mkdir -p $E/results
cd /workspace/camlive
for f in $R/A.json $R/B.json $R/Bp.json $R/BC.json $R/BpC_sustained.json $R/sustained.json; do
  [ -f $f ] || continue
  nice -n 10 .venv/bin/python -m cam_live.eval.competence remeasure $f --out $E/results/$(basename $f) || echo "remeasure failed $f"
done
mkdir -p $E/results/head
for f in $R/head/*_seed1.json; do
  [ -f $f ] || continue
  nice -n 10 .venv/bin/python -m cam_live.eval.competence remeasure $f --out $E/results/head/$(basename $f) || echo "remeasure failed $f"
done
ls $E/results/*.json | xargs nice -n 10 .venv/bin/python -m cam_live.eval.competence table --markdown $E/table.md > /dev/null
ls $E/results/head/*.json 2>/dev/null | xargs -r nice -n 10 .venv/bin/python -m cam_live.eval.competence table --markdown $E/table_head.md > /dev/null
dirs=""; for d in A_s0 B_s0 Bp_s0 sustained/Bp_s0 head/A_s1 head/B_s1 head/Bp_s1; do [ -d $R/$d ] && dirs="$dirs $R/$d"; done
nice -n 10 .venv/bin/python -I $CB/decision_sources.py $E/decision_sources.json $dirs > /dev/null
cat $E/table.md

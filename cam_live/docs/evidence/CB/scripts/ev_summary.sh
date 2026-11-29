#!/bin/bash
# CB2 summary: proposals per arm / seed, remeasure, paired differences, table
CB=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB
R=/workspace/camlive/runs/cam_live/cb/ev
E=/workspace/camlive/cam_live/docs/evidence/CB
mkdir -p $E/results/ev
cd /workspace/camlive
for f in $R/*_s[0-9].json; do
  b=$(basename $f .json); arm=${b%_s*}; seed=${b##*_s}
  d=$R/${arm}_s${seed}
  [ -d $d ] || continue
  nice -n 10 .venv/bin/python -I $CB/proposal_repeats.py /tmp/p_$$.json $d > /dev/null && \
    .venv/bin/python -c "import json,sys; d=json.load(open('/tmp/p_$$.json')); v=list(d.values())[0]['objectives']; json.dump(v, open('$R/proposals_${arm}_s${seed}.json','w'), indent=1)"
  nice -n 10 .venv/bin/python -m cam_live.eval.competence remeasure $f --out $E/results/ev/$b.json > /dev/null 2>&1 || cp $f $E/results/ev/$b.json
done
rm -f /tmp/p_$$.json
cp $R/proposals_*.json $E/results/ev/ 2>/dev/null
nice -n 10 .venv/bin/python -I $CB/paired.py $E/results/ev $E/cb2_paired.json
ls $E/results/ev/E*_s*.json | xargs nice -n 10 .venv/bin/python -m cam_live.eval.competence table --markdown $E/table_cb2.md > /dev/null

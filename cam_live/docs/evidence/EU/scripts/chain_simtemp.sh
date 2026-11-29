#!/bin/bash
# EU section 8: the content-match temperature fitted on the inner validation split, per backbone (same rotation:
# live runs held out by run, seeds 0-2, arm ro_kd_lin); controls with the temperature fixed at 1 and the same
# inner criterion (NLL of p(ok) + NLL of p(new)).
cd /workspace/camlive/runs/cam_live/eu
PY=/workspace/camlive/.venv/bin/python
for C in qwen:emb_cache_v2.pt orn:ornith/emb_cache_ornith.pt; do
  T=${C%%:*}; F=${C#*:}
  $PY scripts/eu_rotate.py --arms ro_kd_lin --seeds 0,1,2 --cache $F --select ok+new --sim-temps 1 \
    --out ornith/st_ctrl_$T.json > ornith/st_ctrl_$T.log 2>&1
  echo "$(date -u +%H:%M:%S) ctrl $T rc=$?" >> ornith/simtemp.log
  $PY scripts/eu_rotate.py --arms ro_kd_lin --seeds 0,1,2 --cache $F --select ok+new --sim-temps 0.25,0.5,1,2 \
    --out ornith/st_grid_$T.json > ornith/st_grid_$T.log 2>&1
  echo "$(date -u +%H:%M:%S) grid $T rc=$?" >> ornith/simtemp.log
done
echo "$(date -u +%H:%M:%S) done" >> ornith/simtemp.log

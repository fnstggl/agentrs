#!/bin/bash
# LC: v1 / v2 / v3 lifetimes side by side (symlinks in cmp/), paired by world
L=/workspace/camlive/runs/cam_live/lc; C=/workspace/camlive/cam_live
P="v5/L1:v5/NL,v5/L1:v2abl/L1,v5/L1:v3/L,v4/L:v4/NL,v4/L:v3/L,v4/L:v2/LnoP,v3/L:v2/L,v3/L:v3/NL,v2/L:v2/NL,v2/L:v2/R,v1/L:v1/NL,v2/L:v1/L,v2/LnoP:v2/L"
for f in 0 4; do PYTHONPATH=$C/src /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_report.py $L/cmp --pairs $P --from-obj $f --out $L/cmp/report_from$f > /dev/null; done

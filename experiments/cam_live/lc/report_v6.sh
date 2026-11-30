#!/bin/bash
# LC v6 against v2 and the no-update twins (cmp/ symlinks), paired by world
L=/workspace/camlive/runs/cam_live/lc; C=/workspace/camlive/cam_live
P="v6/L:v2/L,v6/L:v6/NL,v6/L:v2/NL,v6/NL:v2/NL,v2/L:v2/NL"
for f in 0 4; do PYTHONPATH=$C/src /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_report.py $L/cmp --pairs $P --from-obj $f --out $L/v6/report_from$f > /dev/null; done

#!/bin/bash
# LC v2-xl: 24 objectives per lifetime, paired by world, by objective block (0-7, 8-15, 16-23) and over all
L=/workspace/camlive/runs/cam_live/lc; C=/workspace/camlive/cam_live; R=$L/v2xl
P="p1/L:p1/NL,p1/L:p1/R,p1/R:p1/NL"
PY="/workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_report.py $R --pairs $P"
export PYTHONPATH=$C/src
$PY --out $R/report_all > /dev/null
$PY --from-obj 0 --to-obj 7 --out $R/report_0_7 > /dev/null
$PY --from-obj 8 --to-obj 15 --out $R/report_8_15 > /dev/null
$PY --from-obj 16 --to-obj 23 --out $R/report_16_23 > /dev/null

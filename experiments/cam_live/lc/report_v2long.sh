#!/bin/bash
# LC v2-long: 16 objectives per lifetime, paired by world (all, objectives 8-15, objectives 12-15)
L=/workspace/camlive/runs/cam_live/lc; C=/workspace/camlive/cam_live; R=$L/v2long
for f in 0 8 12; do PYTHONPATH=$C/src /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_report.py $R --pairs p1/L:p1/NL,p1/L:p1/R,p1/R:p1/NL --from-obj $f --out $R/report_from$f > /dev/null; done

#!/bin/bash
# LC: the paired report over every phase of main_gpu (docs/LC.md 5)
R=${1:-/workspace/camlive/runs/cam_live/lc/main_gpu}
C=/workspace/camlive/cam_live
P="p1/L:p1/NL,p1/L:p1/R,p1/L:p2/L1,p1/L:p2/Lh,p1/L:p2/LnoA,p1/L:p2/LnoH,p1/L:p2/LnoT,p3/E:p3/Ef,p3/Ec:p3/Ef,p3/Eh:p3/Ef,p3/Enl:p3/NLf,p3/E:p3/Enl,p3/Ef:p3/NLf,p3h/Hc:p3h/Hf,p3h/Hh:p3h/Hf,p3h/Hb:p3h/Hf,p4/Ex:p4/Efx"
PYTHONPATH=$C/src /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_report.py $R --pairs $P --out $R/report
PYTHONPATH=$C/src /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_report.py $R --pairs $P --from-obj 2 --out $R/report_from2 > /dev/null

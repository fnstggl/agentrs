#!/bin/bash
# fwait.sh <log> <stream> <scenario> <arm> <reps> <windows...>: wait for each window-end snapshot of a forms stream, then test.
log=$1; stream=$2; scen=$3; arm=$4; reps=$5; shift 5
PY=/home/user/swm_ext/venv/bin/python; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for w in "$@"; do
  while [ ! -f /home/user/swm_ext/slbx_runs/forms_$stream/snap_w$w.json ]; do sleep 20; done
  for r in $(seq 1 $reps); do
    $PY "$HERE/forms.py" test --scenario $scen --window $w --arm $arm --rep $r --memory forms:$stream:w$w --workers 6 >> /home/user/swm_ext/slbx_runs/logs/$log.log 2>&1
  done
done
echo DONE >> /home/user/swm_ext/slbx_runs/logs/$log.log

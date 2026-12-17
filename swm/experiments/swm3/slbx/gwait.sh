#!/bin/bash
# gwait.sh <logname> <stream> <scenario> <arm> <reps> <windows...>: for each window, wait for the stream's window-end
# snapshot, then run the window's test tasks <reps> times with it.
log=$1; stream=$2; scen=$3; arm=$4; reps=$5; shift 5
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for w in "$@"; do
  while [ ! -f /home/user/swm_ext/slbx_runs/gate_$stream/snap_w$w.json ]; do sleep 20; done
  for r in $(seq 1 $reps); do "$HERE/gchain.sh" ${log}_w${w}_r$r "$scen $w $arm $r gate:$stream:w$w"; done
done

#!/bin/bash
# CPU phase: once a learning lifetime (world W, seed S, arm A) has finished its 12 objectives, run its weights-only
# held-out evaluation; MSF (the strategic mechanism with the seed's pre-learning weights) once per (W, S).
set -u
WT=/workspace/agentrs-wt-multiscale
S_=$WT/cam_live/scripts/ms_accept.sh
R=$WT/runs/cam_live/ms/cpu
for W in 0 1; do for S in 1 2; do
  (MS_THREADS=4 bash $S_ eval cpu $W MSF fresh $S) &
  for A in L MS0 MS MSh; do
    ( until [ "$(grep -c '"objective": "P-SLS-'$W'-'$S'-11"' $R/w$W/learn_${A}_s$S.log 2>/dev/null)" -ge 1 ]; do sleep 30; done
      MS_THREADS=4 bash $S_ eval cpu $W $A $R/w$W/learn_${A}_s$S/agent_checkpoint $S ) &
  done
done; done
wait
echo "held-out done $(date -u +%FT%TZ)"

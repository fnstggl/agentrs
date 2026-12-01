#!/bin/bash
# R7 arms (after the shared cycle 0 has finished), in parallel on the GPU pool. The no-replay arm (current_all) is
# deferred: launch it with  ARMS="current_all:none:current" scripts/launch_gated_arms.sh
G=/workspace/cam-reuse/experiments/pathA/gated
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
until $PY -c "import json,sys; s=json.load(open('$G/shared/state.json')); sys.exit(0 if 'finished' in s else 1)" 2>/dev/null; do
  sleep 60
done
for spec in ${ARMS:-replay_all:none:replay replay_gate:val:replay anchor_all:none:anchor}; do
  IFS=: read arm gate recipe <<< "$spec"
  $PY scripts/run_gated_lifetime.py --out $G/$arm --arm $arm --gate $gate --recipe $recipe --shared $G/shared --probe \
    >> $G/$arm.driver.log 2>&1 &
  sleep 5
done
wait
echo "R7 arms done: ${ARMS:-default} $(date)" >> $G/arms.done

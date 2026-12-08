#!/bin/bash
# REHAB-A lane queue (one per CPU). usage: run_lane.sh <cpu> <fwd|rev|mid> [pid-to-wait-for]
# Waits for A1 (unless SKIP_WAIT=1) and optionally for a process, smoke-tests A2-A4 once (lane fwd), then walks all
# A2 / A3 / A4 cells in the lane's order. Cells are claimed with RUNNING.lock (expkit.run_cell); finished cells are
# skipped (DONE.json). The body is one function so that editing this file never affects a running lane.
main() {
set -u
CPU=$1; ORD=$2; WAITPID=${3:-}
R=/workspace/agentrs-wt-clr/research/continual_learning
S=$R/cam_rehab/A/scripts
PY=/workspace/venvs/clr/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CAMREHAB_CPU=$CPU
cd $R
SM=/tmp/claude-0/-workspace/9fa0fa68-283f-4160-9053-86f2d5e699dd/scratchpad/smoke
MARK=$R/results/cam_rehab/A/logs/SMOKE_OK
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2>/dev/null; do sleep 10; done
[ "${SKIP_WAIT:-0}" = 1 ] || while pgrep -f "a1_lifetime.py --seeds" >/dev/null; do sleep 20; done
echo "[$(date -u +%T)] lane $CPU: start"
if [ "$ORD" = fwd ] && [ "${SKIP_WAIT:-0}" != 1 ]; then
  rm -rf $SM; mkdir -p $SM; ok=1
  CAMREHAB_SMOKE=1 CAMREHAB_RESULTS=$SM taskset -c $CPU $PY -u $S/a2_usefulness.py --seeds 0 --conds frozen,cam_live || ok=0
  CAMREHAB_SMOKE=1 CAMREHAB_RESULTS=$SM taskset -c $CPU $PY -u $S/a3_plasticity.py --seeds 0 --learners aged_sparse,fresh || ok=0
  CAMREHAB_SMOKE=1 CAMREHAB_RESULTS=$SM taskset -c $CPU $PY -u $S/a4_ablation.py --seeds 0 --cells full,freeze:trunk,remove:core_blocks,remove:lcl_verified || ok=0
  n_fail=$(find $SM -name FAILED.json | wc -l)
  echo "[$(date -u +%T)] smoke ok=$ok failed_cells=$n_fail"
  if [ $ok -ne 1 ] || [ $n_fail -ne 0 ]; then echo "SMOKE FAILED: stopping"; echo fail > $MARK.fail; exit 1; fi
  touch $MARK
elif [ "${SKIP_WAIT:-0}" != 1 ]; then
  while [ ! -f $MARK ]; do [ -f $MARK.fail ] && { echo "SMOKE FAILED (other lane): stopping"; exit 1; }; sleep 15; done
fi
A4CELLS="full,freeze:tokenizer,freeze:core_blocks,freeze:core_state,freeze:encoders,freeze:trunk,freeze:feature_map,freeze:lcl_attend,freeze:lcl_value,remove:lcl_attend,remove:trunk,remove:core_blocks,remove:world,remove:transition,remove:fast_prior,remove:lcl_verified,remove:retention"
if [ "$ORD" = fwd ]; then
  A2S="0 1 2 3 4"; A3S="0 1 2"; A4S="0 1 2"; A4C=$A4CELLS
elif [ "$ORD" = alt ]; then
  A2S="3"; A3S="0"; A4S="1 2 0"; A4C=$(echo $A4CELLS | tr ',' '\n' | tac | paste -sd,)
elif [ "$ORD" = mid ]; then
  A2S="2 1 3 0 4"; A3S="1 0 2"; A4S="1 0 2"; A4C=$A4CELLS
else
  A2S="4 3 2 1 0"; A3S="2 1 0"; A4S="2 1 0"; A4C=$(echo $A4CELLS | tr ',' '\n' | tac | paste -sd,)
fi
for s in $A2S; do taskset -c $CPU $PY -u $S/a2_usefulness.py --seeds $s; done
for s in $A3S; do taskset -c $CPU $PY -u $S/a3_plasticity.py --seeds $s; done
for s in $A4S; do taskset -c $CPU $PY -u $S/a4_ablation.py --seeds $s --cells $A4C; done
echo "[$(date -u +%T)] lane $CPU QUEUE_DONE"
}
main "$@"
exit

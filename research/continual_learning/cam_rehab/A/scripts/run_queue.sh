#!/bin/bash
# REHAB-A queue (one CPU): wait for A1, smoke-test A2-A4 (scratch dir), then run A2, A3, A4. Resumable: finished
# cells are skipped. Log: results/cam_rehab/A/logs/queue.log
set -u
R=/workspace/agentrs-wt-clr/research/continual_learning
S=$R/cam_rehab/A/scripts
PY=/workspace/venvs/clr/bin/python
CPU=${CAMREHAB_CPU:-102}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CAMREHAB_CPU=$CPU
cd $R
ev() { taskset -c $CPU $PY -c "import sys; sys.path.insert(0,'$S'); import expkit; expkit.registry_event('$1','$2', cpus='$CPU')"; }
while pgrep -f "a1_lifetime.py --seeds" >/dev/null; do sleep 30; done
echo "[$(date -u +%T)] A1 finished"
ev CAM-REHAB-A1 completed
SM=/tmp/claude-0/-workspace/9fa0fa68-283f-4160-9053-86f2d5e699dd/scratchpad/smoke
rm -rf $SM; mkdir -p $SM
ok=1
CAMREHAB_SMOKE=1 CAMREHAB_RESULTS=$SM taskset -c $CPU $PY -u $S/a2_usefulness.py --seeds 0 --conds frozen,cam_live || ok=0
CAMREHAB_SMOKE=1 CAMREHAB_RESULTS=$SM taskset -c $CPU $PY -u $S/a3_plasticity.py --seeds 0 --learners aged_sparse,fresh || ok=0
CAMREHAB_SMOKE=1 CAMREHAB_RESULTS=$SM taskset -c $CPU $PY -u $S/a4_ablation.py --seeds 0 --cells full,freeze:trunk,remove:core_blocks,remove:lcl_verified || ok=0
n_fail=$(find $SM -name FAILED.json | wc -l)
echo "[$(date -u +%T)] smoke ok=$ok failed_cells=$n_fail"
if [ $ok -ne 1 ] || [ $n_fail -ne 0 ]; then echo "SMOKE FAILED: stopping"; exit 1; fi
for E in A2:a2_usefulness.py:"--seeds 0,1,2,3,4" A3:a3_plasticity.py:"--seeds 0,1,2" A4:a4_ablation.py:"--seeds 0,1,2"; do
  X=${E%%:*}; rest=${E#*:}; script=${rest%%:*}; args=${rest#*:}
  ev CAM-REHAB-$X started
  taskset -c $CPU $PY -u $S/$script $args
  ev CAM-REHAB-$X completed
  echo "[$(date -u +%T)] $X finished"
done
echo QUEUE_DONE

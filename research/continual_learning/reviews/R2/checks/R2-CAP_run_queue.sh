#!/bin/bash
# R2-CAP sequential check queue (one process at a time on CPU 49, 1 thread). Logs next to each script.
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
P="taskset -c 49 /workspace/venvs/clr/bin/python"
C=reviews/R2/checks
while pgrep -f "R2-CAP_on_X2_fork_growth.py" >/dev/null; do sleep 5; done
for s in R2-CAP_on_X2_fork_order R2-CAP_on_X2_equal_budget_baselines R2-CAP_on_H1_protect_capacity \
         R2-CAP_on_H1_hashmap_equal_bytes R2-CAP_on_H1_wta_balance R2-CAP_on_H1_dual_growth R2-CAP_on_H1_knn_generalization; do
  echo "$(date -u +%T) start $s" >> $C/R2-CAP_run_queue.log
  timeout 1500 $P $C/$s.py > $C/$s.log 2>&1
  echo "$(date -u +%T) end $s rc=$?" >> $C/R2-CAP_run_queue.log
done
echo "$(date -u +%T) QUEUE_DONE" >> $C/R2-CAP_run_queue.log

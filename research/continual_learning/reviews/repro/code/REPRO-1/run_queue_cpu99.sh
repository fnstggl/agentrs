#!/bin/bash
# REPRO-1 sequential queue on CPU 99 (H2 builder-code reruns, then X1 builder-code reruns). Logs in logs/.
R=/workspace/agentrs-wt-clr/research/continual_learning
cd $R
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src TORCH_THREADS=1
P=/workspace/venvs/clr/bin/python
C=reviews/repro/code/REPRO-1
L=$C/logs
while kill -0 "$1" 2>/dev/null; do sleep 5; done
export REPRO_OUT=$R/$C/out/h2_builder H2_SCRATCH=$R/$C/out/h2_builder/persist_tmp
mkdir -p $REPRO_OUT
B=$C/h2/builder_copy
taskset -c 99 $P $B/exp_facts.py --learner psm_bitwise_grow --tasks 1000 --facts_per_task 10 --seed 0 > $L/h2b_facts_s0.log 2>&1
taskset -c 99 $P $B/exp_facts.py --learner psm_bitwise_grow --tasks 1000 --facts_per_task 10 --seed 7 > $L/h2b_facts_s7.log 2>&1
taskset -c 99 $P $B/exp_saturation.py --seed 0 --modes bitwise > $L/h2b_sat_s0.log 2>&1
taskset -c 99 $P $B/exp_saturation.py --seed 5 --modes bitwise > $L/h2b_sat_s5.log 2>&1
taskset -c 99 $P $B/exp_saturation.py --seed 0 --modes nullspace --configs 2x2,2x4 > $L/h2b_sat_null_s0.log 2>&1
for part in B C D; do taskset -c 99 $P $B/exp_drift.py --part $part --seed 0 > $L/h2b_drift_${part}_s0.log 2>&1; done
taskset -c 99 $P $B/exp_drift.py --part C --seed 5 > $L/h2b_drift_C_s5.log 2>&1
taskset -c 99 $P $B/exp_persist.py --seed 0 > $L/h2b_persist_s0.log 2>&1
echo H2_BUILDER_DONE > $L/h2b_done.marker
export REPRO_OUT=$R/$C/out/x1_builder
mkdir -p $REPRO_OUT
taskset -c 99 $P $C/x1/builder_lib_admission.py --seeds 0 7 > $L/x1b_admission.log 2>&1
cd $R/proposals/X1/proto
RF_LS=0.2 RF_LAM=1e-3 TILE_ETA=1.0 RFSGD_LR=1e-2 HAT_WIDTHS=0.5,0.25,0.125 HAT_LAM=0.1 taskset -c 99 $P $R/$C/x1/builder_copy/exp1.py 0 AEN0_hat > $R/$L/x1b_exp1_s0_hat.log 2>&1
RF_LS=0.2 RF_LAM=1e-3 TILE_ETA=1.0 RFSGD_LR=1e-2 HAT_WIDTHS=0.5,0.25,0.125 HAT_LAM=0.1 taskset -c 99 $P $R/$C/x1/builder_copy/exp1.py 7 AEN0_hat > $R/$L/x1b_exp1_s7_hat.log 2>&1
echo X1_BUILDER_DONE > $R/$L/x1b_done.marker

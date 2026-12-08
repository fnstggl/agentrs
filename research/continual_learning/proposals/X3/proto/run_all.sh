#!/bin/bash
# ARCH-X3 prototype: every command used for the reported results (CPU research lane only).
# Tuning used dev seed 100 only (dev_diag.py, results/dev_*).  v1 = whole-window decision rule (first runs),
# v2 = change-point-aware decision rule (final).  v1 results were produced before the --rule flag existed; the
# flag reproduces the identical v1 code path (cp_decide=False).
set -e
cd "$(dirname "$0")"
PY=/workspace/venvs/clr/bin/python
TS="taskset -c 48-55,96-103 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
M=FML,TML,JointRidge,ForgetRidge,MLP+replay
for R in v1 v2; do
  # E1 + E2: 100 task shifts x 100 steps, 3 evaluation seeds (seed 0 also saves the library for the restart test)
  $TS $PY run_main.py --rule $R --seed 0 --nseg 100 --seglen 100 --ckpts 10,25,50,75,100 --plan_ckpts 25,100 \
      --n_plan 6 --methods $M --out results/main_s0_$R.json --save_fml results/fml_s0_$R > results/main_s0_$R.log 2>&1 &
  for s in 1 2; do
    $TS $PY run_main.py --rule $R --seed $s --nseg 100 --seglen 100 --ckpts 10,25,50,75,100 --plan_ckpts 25,100 \
        --n_plan 6 --methods $M --out results/main_s${s}_$R.json > results/main_s${s}_$R.log 2>&1 &
  done
  wait
  # fresh-process restart + exactness check
  $TS $PY test_persistence.py results/fml_s0_$R 0
  $PY summarize.py results/main_s0_$R.json results/main_s1_$R.json results/main_s2_$R.json
done
# well-specified check of T4 (and of duplicate spawning after genuine changes)
$TS $PY check_T4.py 3,6,10 v2 > results/check_T4_v2.log 2>&1
# stress tests (predicted failure modes), rule v1
for mode in drift coarse hidden; do for s in 0 1 2; do
  $TS $PY run_stress.py --rule v1 --seed $s --mode $mode --nseg 50 --seglen 100 > results/stress_${mode}_s${s}_v1.log 2>&1 &
done; wait; done
$PY summarize_stress.py v1
# stress tests with the final rule v2
for mode in hidden coarse drift; do for s in 0 1 2; do
  $TS $PY run_stress.py --rule v2 --seed $s --mode $mode --nseg 50 --seglen 100 > results/stress_${mode}_s${s}_v2.log 2>&1 &
done; done; wait
$PY summarize_stress.py v2
# diagnostics used in PROPOSAL 6.3 (duplicate-spawn root cause) and Appendix B (dev prior sweep, seed 100 only)
$TS $PY dup_diag.py
$TS $PY dev_diag.py "{'a0':20.0,'b0':0.05}"

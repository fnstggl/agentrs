#!/bin/bash
# Job queue for the IMPL-W experiments (run from research/continual_learning). Each line of the selected job list is
# one process (1 thread; this lane is heavily oversubscribed and 2+ OMP threads were measured ~50x slower for torch).
# Usage: bash results/worlds/jobs.sh <list-name> <parallelism>
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOGS=${IMPLW_LOGS:-results/worlds/logs}
mkdir -p "$LOGS"
PY="taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python results/worlds/run_worlds.py"
CTRL="--pop 80 --horizon 8 --iters 3 --ep-len 25 --eval-eps 2"

jobs_c1() {   # objective shifts, unified dynamics (Continual-Bench analogue), T=20
  for s in 0 1 2; do for ag in random oa mlp-ft mlp-replay rff fqi oa-exact rff-unc; do
    echo "control --kind objective --tasks 20 --eval-every 5 $CTRL --agent $ag --seed $s"; done; done; }
jobs_c2() {   # variant + objective shifts, observed mechanism codes, T=20, 4 recurring variants
  for s in 0 1 2; do for ag in random oa mlp-ft mlp-replay rff fqi; do
    echo "control --kind variant --variants 4 --context codes --tasks 20 --eval-every 5 $CTRL --agent $ag --seed $s"; done; done; }
jobs_clong() {   # 100 objective shifts (seed 0 only: CPU budget)
  for s in 0; do for ag in random oa mlp-ft mlp-replay fqi; do
    echo "control --kind objective --tasks 100 --eval-every 25 --pop 80 --horizon 8 --iters 3 --ep-len 25 --eval-eps 1 --agent $ag --seed $s"; done; done; }
jobs_sup() {   # supervised transition streams
  for s in 0 1 2; do
    for ag in rff oa-exact linear mlp-ft mlp-replay; do
      echo "supervised --tasks 100 --variants 20 --context codes --heldout-variants 10 --eval-every 5 --agent $ag --seed $s"; done
    for ag in rff linear mlp-ft mlp-replay; do
      echo "supervised --tasks 1000 --variants 50 --context codes --ntrain 50 --ntest 100 --max-eval 100 --eval-every 100 --rffd 500 --agent $ag --seed $s"; done
  done; }
jobs_ctrl_rest() {   # remaining control jobs after the first seed-0 batch (core agents first, ablations last)
  C1="control --kind objective --tasks 20 --eval-every 5 $CTRL"
  C2="control --kind variant --variants 4 --context codes --tasks 20 --eval-every 5 $CTRL"
  for ag in mlp-replay rff fqi; do echo "$C2 --agent $ag --seed 0"; done
  for s in 1 2; do for ag in random oa mlp-ft mlp-replay fqi rff; do
    echo "$C1 --agent $ag --seed $s"; echo "$C2 --agent $ag --seed $s"; done; done
  echo "$C1 --agent oa-exact --seed 0"; echo "$C1 --agent rff-unc --seed 0"; }
jobs_misc() {
  for s in 0 1 2; do
    echo "revision --tasks 60 --shift-every 10 --learners ftl_g1 ftl_g0.995 oa_g1 mlp-ft mlp-replay --seed $s"
    for h in 0 1; do echo "stage9 --tasks 200 --eval-every 20 --history $h --agent rff --seed $s"; done
    echo "stage9 --tasks 200 --eval-every 20 --history 1 --agent mlp-ft --seed $s"
    echo "stage9 --tasks 200 --eval-every 20 --history 1 --agent mlp-replay --seed $s"
  done; }

list=$1; par=${2:-4}
"jobs_$list" | xargs -P "$par" -I{} bash -c 'n=$(echo "{}" | tr " " "_" | tr -d "-" | cut -c1-150); '"$PY"' {} > '"$LOGS"'/$n.log 2>&1; echo "done rc=$? {}"'

#!/bin/bash
# usage: queue.sh CPU "arm seed [args]" "arm seed [args]" ...   (runs sequentially on one pinned CPU)
cpu=$1; shift
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
for job in "$@"; do
  name=$(echo $job | tr ' ' '_' | tr -d '-')
  taskset -c $cpu /workspace/venvs/clr/bin/python run_e1.py $job > logs/$name.log 2>&1
done

#!/bin/bash
# Path B lifetimes from a trained checkpoint, one process per world on CPU: in-lifetime learning continues ("arrow",
# weights only: fresh optimisers, empty replay) or the weights are frozen ("arrow_nl").
# usage: CKPT=... OUT=... WORLDS="0 1 2 3 4 5 6 7" OBJ=all1 bash eval_pathB.sh
export CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
mkdir -p $OUT
OBJ=${OBJ:-all1}; WORLDS=${WORLDS:-"0 1 2 3 4 5 6 7"}
for arm in ${ARMS:-arrow arrow_nl}; do
  for w in $WORLDS; do
    $PY scripts/run_servicelab.py --agent $arm --world $w --objectives $OBJ --init $CKPT --init-mode weights --threads 2 --device cpu --ckpt-every 0 --out $OUT/$arm/w$w > $OUT/$arm.w$w.log 2>&1 &
  done
done
wait
echo EVAL DONE

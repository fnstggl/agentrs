#!/bin/bash
# Path B multi-world training runs (pure ARROW; ARROW + Plan2Explore 0.1). DEVICE=cpu|cuda, CUDA_VISIBLE_DEVICES as set.
DEVICE=${DEVICE:-cpu}; THREADS=${THREADS:-12}
export CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS PYTHONUNBUFFERED=1
E=${E:-/workspace/cam-reuse/experiments/pathB}; mkdir -p $E
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
C="\"wm_steps\":8,\"ac_steps\":8,\"ac_start_wm_updates\":500,\"fifo_chunks\":512,\"ltdm_chunks\":512,${EXTRA}\"device\":\"$DEVICE\""
nohup $PY scripts/train_arrow_multiworld.py --out $E/mw_arrow${TAG} --worlds 100-355 --env-steps 200000 --n-envs 64 --ckpt-every 50000 --threads $THREADS --cfg "{$C}" > $E/mw_arrow${TAG}.log 2>&1 &
nohup $PY scripts/train_arrow_multiworld.py --out $E/mw_arrow_p2e${TAG} --worlds 100-355 --env-steps 200000 --n-envs 64 --ckpt-every 50000 --threads $THREADS --cfg "{$C,\"expl_intr_scale\":0.1}" > $E/mw_arrow_p2e${TAG}.log 2>&1 &

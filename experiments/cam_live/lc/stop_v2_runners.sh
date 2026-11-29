#!/bin/bash
for pat in "v2/run_gpu.sh" "\./run_gpu.sh" "run_gpu4.sh" "run_gpu5.sh"; do for p in $(pgrep -f "$pat"); do kill $p; done; done
for p in $(pgrep -f "lc_gpu_batch.py"); do
  if tr '\0' ' ' < /proc/$p/cmdline | grep -q "gpu_2.txt"; then
    if ! pgrep -P $p > /dev/null; then kill $p; echo "killed waiting driver $p"; else echo "driver $p has running jobs: left alone"; fi
  fi
done

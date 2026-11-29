#!/bin/bash
# after hold 1 is released: stop the GPU chain (bash gpu_chain.sh) and its driver while it sleeps between holds
L=/workspace/camlive/runs/cam_live/lc
until grep -q "hold 1 released" $L/main_gpu/driver.log; do sleep 2; done
for p in $(pgrep -f "gpu_chain.sh"); do kill $p; done
for p in $(pgrep -f "lc_gpu_batch.py"); do kill $p; done
sleep 2
echo "$(date -u +%H:%M:%S) chain stopped after hold 1"; pgrep -f "lc_cycle.py run" | wc -l

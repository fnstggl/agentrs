#!/bin/bash
# LC v2-xl (D2 §2 experience scaling): v2 with 24 objectives per lifetime (6 passes). L worlds 0-5 on the GPU (3 arm
# processes, holds <= 720 s + 90 s grace, 60 s gap), L worlds 6-7 on the CPU (10 threads each), NL / R twins on the
# CPU; matched decisions and steps. Hard stop: touch /workspace/camlive/runs/cam_live/lc/v2xl/STOP -> every job stops at its next objective boundary.
L=/workspace/camlive/runs/cam_live/lc; C=/workspace/camlive/runs/cam_live/lc/code_56ace9dd/cam_live; V=/workspace/camlive/runs/cam_live/lc/v2xl
export LC_STOP_FILE=$V/STOP HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
( OMP_NUM_THREADS=10 LC_THREADS=10; export OMP_NUM_THREADS LC_THREADS
  while read -r line; do out=$(echo "$line" | sed -n 's/.*--out \([^ ]*\).*/\1/p'); mkdir -p $out
    PYTHONPATH=$C/src /workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_cycle.py run $line > $out/run.log 2>&1 &
  done < $V/cpu_L.txt; wait; echo "$(date -u +%H:%M:%S) cpu L done" >> $V/chain.log ) &
$C/scripts/lc_batch.sh $C $V/cpu_twins.txt 4 2 >> $V/batch_cpu.log 2>&1 &
/workspace/camlive/.venv_ornith/bin/python $C/scripts/lc_gpu_batch.py $C $V/gpu.txt --slots 3 --hold-s 720 --yield-s 60 --min-free-gb 10 >> $V/driver.log 2>&1
wait
echo "$(date -u +%H:%M:%S) v2xl done" >> $V/chain.log

#!/bin/bash
# LC v2 CPU arms (no GPU): v2 NL / R, then v1's weights-only transfer pairs, all on CPU
B=/workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live/scripts/lc_batch.sh
$B /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live /workspace/camlive/runs/cam_live/lc/v2/cpu_1.txt 8 2 >> /workspace/camlive/runs/cam_live/lc/v2/batch_cpu.log 2>&1
$B /workspace/camlive/runs/cam_live/lc/code_5b3470cf/cam_live /workspace/camlive/runs/cam_live/lc/v2/cpu_2.txt 8 2 >> /workspace/camlive/runs/cam_live/lc/v2/batch_cpu.log 2>&1
echo "$(date -u +%H:%M:%S) cpu done" >> /workspace/camlive/runs/cam_live/lc/v2/chain.log

#!/bin/bash
# CT GPU chain 2: after the staging run (h4), one hold h5: ct_xattn diagnostic held-out + eval-only on unseen stores
CT=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CT
S=$CT/stores
R=/workspace/camlive/runs/cam_live/ct/staging
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock OMP_NUM_THREADS=4 CT_THREADS=4
while ps -p $1 >/dev/null 2>&1; do sleep 5; done
echo "$(date -u +%H:%M:%S) h4 ended" >> $CT/chain.log
STG=$(find $R -name experience.sqlite -path '*learner*' | head -1)
echo "staging store: $STG" >> $CT/chain.log
EVS=$S/live_discord-100-planning-20261128T083454Z/experience.sqlite,$S/st_long_run/experience.sqlite,$S/eval_v5_oe_v3_x0_E_s0_agent/experience.sqlite
if [ -n "$STG" ]; then mkdir -p $S/staging_ct && cp $STG $S/staging_ct/ && { [ -f $STG-wal ] && cp $STG-wal $S/staging_ct/ ; true; } && { [ -d $STG.blobs ] && cp -r $STG.blobs $S/staging_ct/ ; true; }; EVS=$EVS,$S/staging_ct/experience.sqlite; fi
echo "$(date -u +%H:%M:%S) h5 start" >> $CT/chain.log
P="/workspace/camlive/.venv/bin/python -I /workspace/camlive/cam_live/docs/evidence/CT/scripts/ct_replay.py --real --no-lock"
cd /workspace/camlive
nice -n 10 /workspace/camlive/.venv/bin/python -I /workspace/camlive/cam_live/docs/evidence/PS/scripts/ps_gpu_hold.py --hold-s 830 -- \
  "$P --chain --stop-after-heldout --source $S/live_discord-100-planning-20261128T104208Z/experience.sqlite,$S/live_discord-100-planning-20261128T144554Z/experience.sqlite --arms ct_xattn --steps 2 --save-weights $CT/real/w_h5 --out $CT/real/h5_chain_ct_xattn.json" \
  "$P --load-weights $CT/real/w_h2/ct.pt,$CT/real/w_h3/ct_cut3.pt --source $EVS --out $CT/real/h5_eval.json" >> $CT/chain.log 2>&1
echo "$(date -u +%H:%M:%S) h5 end rc=$?" >> $CT/chain.log

#!/bin/bash
# CT GPU chain: after h3, h4 = staging PLAN (arm Bp, CT on, CT-1 hook copy), h5 = one hold: nocf held-out + eval-only
CT=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CT
S=$CT/stores
R=/workspace/camlive/runs/cam_live/ct/staging
CODE=/workspace/camlive/runs/cam_live/ct/code_94a4493_ct1
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock OMP_NUM_THREADS=4 CT_THREADS=4
while ps -p $1 >/dev/null 2>&1; do sleep 5; done
echo "$(date -u +%H:%M:%S) h4 start" >> $CT/chain.log
cd /workspace/camlive
PYTHONPATH=$CODE/cam_live/src CAM_LIVE_HOME=$CT/home CAM_LIVE_EVAL_COMMIT="94a4493+CT-1" nice -n 10 .venv/bin/python -m cam_live.eval.competence run --arm Bp --seed 0 --plan PLAN:staging --plan-decisions 20 --hold-s 820 --objective-s 700 --root $R --out $R/Bp_ct.json --set history_cpc.enabled=true >> $CT/chain.log 2>&1
echo "$(date -u +%H:%M:%S) h4 end rc=$?" >> $CT/chain.log
STG=$(find $R -name experience.sqlite -path '*learner*' | head -1)
echo "staging store: $STG" >> $CT/chain.log
EVS=$S/live_discord-100-planning-20261128T083454Z/experience.sqlite,$S/st_long_run/experience.sqlite,$S/eval_v5_oe_v3_x0_E_s0_agent/experience.sqlite
if [ -n "$STG" ]; then mkdir -p $CT/stores/staging_ct && cp $STG* $CT/stores/staging_ct/ 2>/dev/null; cp -r $STG.blobs $CT/stores/staging_ct/ 2>/dev/null; EVS=$EVS,$CT/stores/staging_ct/experience.sqlite; fi
echo "$(date -u +%H:%M:%S) h5 start" >> $CT/chain.log
P="/workspace/camlive/.venv/bin/python -I /workspace/camlive/cam_live/docs/evidence/CT/scripts/ct_replay.py --real --no-lock"
PYTHONPATH=/workspace/camlive/cam_live/src nice -n 10 /workspace/camlive/.venv/bin/python -I /workspace/camlive/cam_live/docs/evidence/PS/scripts/ps_gpu_hold.py --hold-s 830 -- \
  "$P --chain --stop-after-heldout --source $S/live_discord-100-planning-20261128T104208Z/experience.sqlite,$S/live_discord-100-planning-20261128T144554Z/experience.sqlite --arms ct_nocf --steps 2 --save-weights $CT/real/w_h5 --out $CT/real/h5_chain_ct_nocf.json" \
  "$P --load-weights $CT/real/w_h2/ct.pt,$CT/real/w_h3/ct_cut3.pt --source $EVS --out $CT/real/h5_eval.json" >> $CT/chain.log 2>&1
echo "$(date -u +%H:%M:%S) h5 end rc=$?" >> $CT/chain.log

#!/bin/bash
# EU job 2: the consequence head on Ornith-1.5-9B - same recipe as on Qwen3-4B (held out by run, epochs by inner
# validation; frozen-encoder probe + full replay with the core trained), on Ornith's own stores plus every existing
# text record re-embedded with Ornith (chain_ornith_embed.sh made emb_cache_ornith.pt). Usage, once BB's checkpoints
# and stores exist:
#   ORN_STORES="bb_OBp_s0,bb_OC_s0" ORN_CKPT=/workspace/camlive/runs/cam_live/cb/bb/OBp_s0/agent_checkpoint chain_ornith_cq.sh
# One big model: only the incremental Ornith embedding of the new stores' texts (queues on the lock, then waits <= 180 s
# with it held for 21 GB free); everything after it reads the cache (50m core, ~2 GB).
set -u
cd /workspace/camlive
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HOME=/workspace/.hf_home
E=/workspace/camlive/runs/cam_live/eu
S=$E/scripts
O=$E/ornith
mkdir -p $O/ds_orn
PY=/workspace/camlive/.venv/bin/python
export EU_SET='backbone.name=ornith-ai/Ornith-1.5-9B;backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53;backbone.loader=qwen3_5;backbone.lora_targets=["q_proj","v_proj"];backbone.lora_targets_linear=["in_proj_qkv"];nn.max_prompt_tokens=16384'
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/chain_cq.log; }
# 1. Ornith's own stores -> datasets (records, windows, texts)
ARGS=""
for n in ${ORN_STORES//,/ }; do
  ARGS="$ARGS $($PY -c "import sys; sys.path.insert(0,'$S'); from eu_replay import store_path; print(store_path('$n'))")=$n"
done
log "extract $ARGS"; $PY $S/eu_extract.py $O/ds_orn $ARGS >> $O/chain_cq.log 2>&1; log "extract rc=$?"
# 2. their texts added to the Ornith cache (base: the 4390 re-embedded texts)
for try in $(seq 1 20); do
  log "embed try $try"
  EU_MIN_FREE_GB=21 PYTHONPATH=/workspace/camlive/cam_live/src /workspace/camlive/.venv_ornith/bin/python \
    $S/eu_embed.py $E/ds,$E/ds_la,$O/ds_orn $O/emb_cache_ornith_all2.pt $O/emb_cache_ornith_all.pt >> $O/embed.log 2>&1
  rc=$?; log "embed rc=$rc"; [ $rc -eq 0 ] && break; sleep 60
done
C=$O/emb_cache_ornith_all2.pt
[ -f $C ] || { log "no cache"; exit 1; }
# 3. the deliverable first: an experienced Ornith checkpoint for LA / LL / live attempt 5 (as ckpt_00000094-96):
#    BB's Ornith checkpoint + the consequence head trained by replay on every store (Ornith embeddings), the core
#    frozen at BB's run; held-out report on the last Ornith run and the default held-out stores (never trained on),
#    epochs by inner validation, temperatures fitted on the inner split; shipped head trained on every store
LASTO=$(echo ${ORN_STORES//,/ } | awk '{print $NF}')
if [ -n "${ORN_CKPT:-}" ]; then
  log "experienced"; $PY $S/eu_experienced.py --src $ORN_CKPT --cache $C --out-root $O/experienced --name ckpt_orn_cq${CQ_TAG:-} \
    --add $ORN_STORES --held-add $LASTO --calibrate > $O/experienced${CQ_TAG:-}.log 2>&1; log "experienced rc=$?"
fi
# 4. frozen-encoder probe: Ornith's runs held out by run (>= 3 runs) else by objective, the re-embedded live and
#    workshop runs always in training; seeded core, then the Ornith-trained core of BB's checkpoint
N=$(echo ${ORN_STORES//,/ } | wc -w); UNIT=run; [ $N -lt 2 ] && UNIT=objective
ARMS=ro_kd_lin,ro_kd_lin_cut3,ro_kd_lin_free,z_lin
X=live_104208Z,live_144554Z,live_223555Z,la_runs2_B_s0,la_runs2_C_s0,la_runs4_C_s0,la_runs6_old_C_s0,la_runs6_old_Cx_s0,la_runs6_stalled_C_s0
log "rotate ornith ($UNIT)"; $PY $S/eu_rotate.py --arms $ARMS --seeds 0,1,2 --stores $ORN_STORES --unit $UNIT --tests all \
  --train-extra $X --cache $C --out $O/rotate_orn${CQ_TAG:-}.json > $O/rotate_orn${CQ_TAG:-}.log 2>&1; log "rotate ornith rc=$?"
if [ -n "${ORN_CKPT:-}" ]; then
  log "rotate ornith ckpt"; $PY $S/eu_rotate.py --arms $ARMS --seeds 0,1,2 --stores $ORN_STORES --unit $UNIT --tests all \
    --train-extra $X --cache $C --weights $ORN_CKPT --out $O/rotate_orn_ckpt${CQ_TAG:-}.json > $O/rotate_orn_ckpt${CQ_TAG:-}.log 2>&1
  log "rotate ckpt rc=$?"
fi
# 5. full replay (core trained): each Ornith run held out, trained on the other Ornith runs + the re-embedded live runs
LIVE="live_104208Z,live_144554Z,live_223555Z"
for T in ${ORN_STORES//,/ }; do
  TR=$(for n in ${ORN_STORES//,/ }; do [ $n != $T ] && echo -n "$n,"; done)$LIVE
  log "replay test $T"; $PY $S/eu_replay.py --train $TR --test $T --arms cq,cq_cut3,wm --epochs 8 --eval-at 2,4,6,8 \
    --cache $C --out $O/replay_orn_$T.json > $O/replay_orn_$T.log 2>&1; log "replay $T rc=$?"
done
log "done"

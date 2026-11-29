#!/bin/bash
# EU job 2: once the Ornith cache exists, the full replay (core trained) with attempt 4 held out on Ornith
# embeddings (beside the rotation of chain_ornith_embed.sh: 2 small GPU processes), then the remaining held-out runs
# on both caches.
cd /workspace/camlive/runs/cam_live/eu
PY=/workspace/camlive/.venv/bin/python
O=ornith
until [ -f $O/emb_cache_ornith.pt ] && grep -q "rotate live" $O/chain.log; do sleep 20; done
L="live_104208Z live_144554Z live_223555Z"
run() {  # CACHE TAG TEST
  TR=$(for n in $L; do [ $n != $3 ] && echo -n "$n,"; done | sed 's/,$//')
  $PY scripts/eu_replay.py --train $TR --test $3 --arms cq,cq_cut3,wm --epochs 8 --eval-at 2,4,6,8 --cache $1 \
    --out $O/replay_$2_$3.json > $O/replay_$2_$3.log 2>&1
  echo "$(date -u +%H:%M:%S) $2 $3 rc=$?" >> $O/replay.log
}
run $O/emb_cache_ornith.pt orn live_223555Z
for T in live_104208Z live_144554Z; do
  run emb_cache_v2.pt qwen $T
  run $O/emb_cache_ornith.pt orn $T
done
echo "$(date -u +%H:%M:%S) replays done" >> $O/replay.log

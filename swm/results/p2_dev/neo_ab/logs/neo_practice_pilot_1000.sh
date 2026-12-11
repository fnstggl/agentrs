#!/bin/bash
# PREREG_neo_ab_practice §4: the practice pilot, off-peak at 10:00:50 UTC or later, after a manual hash check.
cd /home/user/agentrs/swm
target=$(date -u -d "today 10:00:50" +%s); now=$(date -u +%s)
[ $now -lt $target ] && sleep $((target-now))
OUT=/home/user/agentrs/swm/results/p2_dev/neo_ab_practice_pilot; mkdir -p $OUT/logs /home/user/agentrs/swm/results/p2_dev/neo_ab/logs
REL=experiments/p2/neo_ab/PREREG_neo_ab_practice.md; WANTP=9162221fe068a21cb54b904378e3ace4de75b8e50ca51bbb672060571d610510
w=$(sha256sum $REL | cut -d' ' -f1); h=$(git show HEAD:swm/$REL | sha256sum | cut -d' ' -f1)
echo "$(date -u +%FT%TZ) practice pilot: working $w head $h want $WANTP" >> /home/user/agentrs/swm/results/p2_dev/neo_ab/logs/practice_prereg.sha256
if [ "$w" != "$WANTP" ] || [ "$h" != "$WANTP" ]; then echo "refused: practice PREREG hash mismatch" >> $OUT/logs/launch.log; exit 2; fi
SN=/home/user/swm_ext/p2_snapshots/neo_a2/r2_4a9c707ae729; SHA=c4f916b3e9d063c7bfe3a8aff8dfdc6f2f0249f597a6053f7c1527d34df8cf28
export NEO_OUT=$OUT NEO_TOTAL_CAP=25.00
bash experiments/p2/neo_ab/launch_neo_ab.sh $SN $SHA learn 1.50 --build swm_flash_1x_practice --pilot --pilot-pool --date 20261210q --baseline-root /home/user/agentrs/swm/results/p2_dev/neo_ab/baseline_cache

#!/bin/bash
# PREREG_neo_ab_practice amendment P2: the practice pilot rerun (20261210r) from neo_a3, after a manual hash check.
cd /home/user/agentrs/swm
OUT=/home/user/agentrs/swm/results/p2_dev/neo_ab_practice_pilot2; mkdir -p $OUT/logs
REL=experiments/p2/neo_ab/PREREG_neo_ab_practice.md; WANTP=3a64b90dff68023865d818f9803b62f518a79e1ac3cfee04b755e405d77b6e42
SN=/home/user/swm_ext/p2_snapshots/neo_a3/r2_5c9586a49701; SHA=c4f916b3e9d063c7bfe3a8aff8dfdc6f2f0249f597a6053f7c1527d34df8cf28
w=$(sha256sum $REL | cut -d' ' -f1); h=$(git show HEAD:swm/$REL | sha256sum | cut -d' ' -f1); s=$(sha256sum $SN/$REL | cut -d' ' -f1)
echo "$(date -u +%FT%TZ) practice pilot2: working $w head $h snapshot $s want $WANTP" >> results/p2_dev/neo_ab/logs/practice_prereg.sha256
if [ "$w" != "$WANTP" ] || [ "$h" != "$WANTP" ] || [ "$s" != "$WANTP" ]; then echo "refused: practice PREREG hash mismatch" >> $OUT/logs/launch.log; exit 2; fi
export NEO_OUT=$OUT NEO_TOTAL_CAP=25.00
bash experiments/p2/neo_ab/launch_neo_ab.sh $SN $SHA learn 1.50 --build swm_flash_1x_practice --pilot --pilot-pool --date 20261210r --baseline-root /home/user/agentrs/swm/results/p2_dev/neo_ab/baseline_cache

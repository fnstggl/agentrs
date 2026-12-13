#!/bin/bash
# PREREG_neo_ab_practice §5 (+ amendment P2): the full practice build, from neo_a3, after the manual hash check.
# Run by window_runner.py in each off-peak window; the harness resumes from the build's checkpoint.
cd /home/user/agentrs/swm
REL=experiments/p2/neo_ab/PREREG_neo_ab_practice.md; WANTP=3a64b90dff68023865d818f9803b62f518a79e1ac3cfee04b755e405d77b6e42
SN=/home/user/swm_ext/p2_snapshots/neo_a3/r2_5c9586a49701; SHA=c4f916b3e9d063c7bfe3a8aff8dfdc6f2f0249f597a6053f7c1527d34df8cf28
w=$(sha256sum $REL | cut -d' ' -f1); h=$(git show HEAD:swm/$REL | sha256sum | cut -d' ' -f1); s=$(sha256sum $SN/$REL | cut -d' ' -f1)
echo "$(date -u +%FT%TZ) practice full build: working $w head $h snapshot $s want $WANTP" >> results/p2_dev/neo_ab/logs/practice_prereg.sha256
if [ "$w" != "$WANTP" ] || [ "$h" != "$WANTP" ] || [ "$s" != "$WANTP" ]; then echo "$(date -u +%FT%TZ) refused: practice PREREG hash mismatch" >> results/p2_dev/neo_ab/logs/launch.log; exit 2; fi
export NEO_OUT=/home/user/agentrs/swm/results/p2_dev/neo_ab NEO_TOTAL_CAP=25.00
exec bash experiments/p2/neo_ab/launch_neo_ab.sh $SN $SHA learn 8.00 --build swm_flash_1x_practice --date 20261211 --baseline-root /home/user/agentrs/swm/results/p2_dev/neo_ab/baseline_cache

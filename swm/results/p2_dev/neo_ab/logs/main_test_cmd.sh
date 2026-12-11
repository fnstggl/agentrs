#!/bin/bash
# PREREG_neo_ab_dev §8/§10 (amendment 1): the main test phase from neo_a1. usage: main_test_cmd.sh KIND SHARD
#   KIND base  : baseline, 81 test_dev tasks x 2 reps (variance check: 2), cap 2.30 (2 x $1.15)
#   KIND prim  : swm_pro_1x:all x 2 reps, cap 2.90 (2 x $1.45)
#   KIND other : swm_pro_1x:kn, :kn+map, :kn+skills, swm_flash_1x:all x 1 rep, cap 5.80 (4 x $1.45)
cd /home/user/agentrs/swm
SN=/home/user/swm_ext/p2_snapshots/neo_a1/r2_806963498841; SHA=c4f916b3e9d063c7bfe3a8aff8dfdc6f2f0249f597a6053f7c1527d34df8cf28
export NEO_OUT=/home/user/agentrs/swm/results/p2_dev/neo_ab NEO_TOTAL_CAP=25.00
P="--date 20261210 --baseline-root /home/user/agentrs/swm/results/p2_dev/neo_ab/baseline_cache"
L=experiments/p2/neo_ab/launch_neo_ab.sh
case "$1" in
  base)  exec bash $L $SN $SHA baseline 2.30 --executor ds-flash --reps 2 --shard $2 $P ;;
  prim)  exec bash $L $SN $SHA test 2.90 --variant swm_pro_1x:all --reps 2 --shard $2 $P ;;
  other) exec bash $L $SN $SHA test 5.80 --variant swm_pro_1x:kn --variant swm_pro_1x:kn+map --variant swm_pro_1x:kn+skills --variant swm_flash_1x:all --reps 1 --shard $2 $P ;;
  *) echo "unknown kind $1" >&2; exit 2 ;;
esac

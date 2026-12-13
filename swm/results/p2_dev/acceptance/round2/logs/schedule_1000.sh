#!/bin/bash
# Round-2 schedule (PREREG_round2.md "Order and timing", approved): sleeps until 10:00:30 UTC (off-peak), then
# A-R2, E-R2 and H2-learn together; B-R2 and G-R2 when A-R2 has ended; H2-label ($0) when H2-learn has ended.
# H2-measure is started by hand once gold.json is committed. Every run goes through round2_launch.sh (frozen
# snapshot, files hash checked, pinned ledger), which logs start and end to launch.log.
set -u
cd /home/user/agentrs/swm
SN=/home/user/swm_ext/p2_snapshots/r2_940c21a3f880
L=experiments/p2/round2_launch.sh
LOG=results/p2_dev/acceptance/round2/logs/launch.log
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
START="2026-12-10 10:00:30"
log "schedule: A, E, H2-learn at $START UTC; then B and G after A, H2-label after H2-learn"
target=$(date -u -d "$START" +%s)
while [ "$(date -u +%s)" -lt "$target" ]; do sleep 30; done
( bash $L $SN A 4.65 --workers 8
  if [ -f results/p2_dev/acceptance/round2/A/ab_live/summary.json ]; then
    bash $L $SN B 0.27 --workers 8 &
    bash $L $SN G 1.32 --workers 6 &
    wait
  else log "B and G not started: A-R2 wrote no summary"; fi ) &
( bash $L $SN E 3.15 --workers 3 ) &
( bash $L $SN H2-learn 2.51
  if [ -f results/p2_dev/acceptance/round2/H2/ab_live/learn.json ]; then bash $L $SN H2-label 2.51
  else log "H2-label not started: H2-learn wrote no learn.json"; fi ) &
wait
log "schedule: all scheduled runs ended"

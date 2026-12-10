#!/bin/bash
# Scheduled launch of the criterion-A task-score ablation (PREREG_live_A_taskablation.md).
# Waits (sleeping, in this background job) until 04:00:30 UTC, then runs 5 shards of the frozen runner and the analysis.
set -u
SN=/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606
OUT=/home/user/agentrs/swm/results/p2_dev/acceptance/A_taskablation
PY=/home/user/swm_ext/venvs/automationbench/bin/python
RUN=$SN/experiments/p2_ablation/a_task_ablation.py
RID=p2acc_live_Aabl_20261210
START="2026-12-10 04:00:30"
mkdir -p "$OUT"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/launch.log"; }
log "scheduled: start at $START UTC; runner sha256 $(sha256sum "$RUN" | cut -d' ' -f1)"
target=$(date -u -d "$START" +%s)
while [ "$(date -u +%s)" -lt "$target" ]; do sleep 30; done
export SWM_SRC=$SN/src PYTHONPATH=$SN/src SWM_COST_LEDGER=/home/user/agentrs/swm/results/cost_ledger.jsonl
log "start: 5 shards, run id $RID, cap 1.40"
for i in 0 1 2 3 4; do
  "$PY" "$RUN" run --shard "$i" --nshards 5 --run-id "$RID" --cap 1.40 --out "$OUT" > "$OUT/shard$i.stdout" 2>&1 &
done
wait
log "shards finished"
"$PY" "$RUN" analyze --run-id "$RID" --out "$OUT" > "$OUT/analyze.stdout" 2>&1
log "analysis written (rc $?)"

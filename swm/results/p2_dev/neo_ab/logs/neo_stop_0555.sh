#!/bin/bash
# Amendment 1: stop any NEO harness command still running at 05:55 UTC before the 06:00 peak guard trips.
target=$(date -u -d "today 05:55:00" +%s); now=$(date -u +%s)
[ $now -lt $target ] && sleep $((target-now))
pids=$(pgrep -f "p2_snapshots/neo_a1/r2_806963498841/experiments/p2/neo_ab/harness.py")
echo "$(date -u +%FT%TZ) neo_stop_0555: running pids: ${pids:-none}" >> /home/user/agentrs/swm/results/p2_dev/neo_ab_pilot/logs/launch.log
[ -n "$pids" ] && kill -TERM $pids
exit 0

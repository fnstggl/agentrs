#!/bin/bash
# Launch the Phase 3 PRIMARY training (G3-P3-A2-elementary-discovery-v1; draft 6.7 step 5; D6-114 lane plan).
# Run ONLY after the registration commit is pushed, from the lead checkout:
#   bash crucible6/scripts/p3_lead/launch_primary.sh <registration commit>
# It moves the dedicated worktree /workspace/agentrs-wt-c6-p3reg to that commit (must be clean), then starts, each
# detached and under taskset on its own CPUs:
#   * 6 CAM queues, one physical core each (28-33 with siblings 84-89): cam s50..s55;
#   * 12 fused queues on single CPUs 34-39, 90-95: ppo_icm+ppo (34-39) and wm_dreamer (90-95), seeds 50..55;
#   * the disk guard (CPU 27), which pauses OUR training processes below 15 GB free and resumes them at 16 GB.
# Queue PIDs go to /workspace/crucible6-runs/p3/launch/queues.pid (wait on and kill ONLY these PIDs).
set -euo pipefail
REG=${1:?registration commit}
WT=/workspace/agentrs-wt-c6-p3reg
L=/workspace/crucible6-runs/p3/launch
HERE="$(cd "$(dirname "$0")" && pwd)"
git -C "$WT" fetch -q origin 2>/dev/null || true
git -C "$WT" checkout -q --detach "$REG"
[[ -z $(git -C "$WT" status --porcelain) ]] || { echo "worktree not clean"; exit 1; }
git -C /workspace/agentrs-wt-c6 branch -r --contains "$REG" | grep -q . || { echo "registration commit not pushed"; exit 1; }
mkdir -p "$L/logs"
cp "$HERE/p3_queue.sh" "$HERE/p3_diskguard.sh" "$L/"
: > "$L/queues.pid"
start() {  # name cpus jobs...
  local n=$1 c=$2; shift 2
  taskset -c "$c" setsid nohup bash "$L/p3_queue.sh" "$n" "$c" "$WT/crucible6" "$@" > "$L/logs/queue-$n.log" 2>&1 < /dev/null &
  echo $! >> "$L/queues.pid"
}
s=50; for c in 28 29 30 31 32 33; do start "cam$s" "$c,$((c + 56))" "cam:$s"; s=$((s + 1)); done
s=50; for c in 34 35 36 37 38 39; do start "f$c" "$c" "ppo_icm:$s" "ppo:$s"; s=$((s + 1)); done
s=50; for c in 90 91 92 93 94 95; do start "f$c" "$c" "wm_dreamer:$s"; s=$((s + 1)); done
taskset -c 27 setsid nohup bash "$L/p3_diskguard.sh" "$L/queues.pid" > "$L/logs/diskguard.log" 2>&1 < /dev/null &
echo $! > "$L/diskguard.pid"
echo "started $(wc -l < "$L/queues.pid") queues; guard $(cat "$L/diskguard.pid"); worktree $(git -C "$WT" rev-parse --short HEAD)"

#!/bin/bash
# experiments/swm3/arch/confirm.sh <task: bsm|db> <run index> <arch switches of the improved arm> [extra args of the improved arm]
# The one confirmation (results/swm3/arch/PREREG.md): the pre-change system and the improved system on the task's
# full default schedule, permutation <run index>, one run each, concurrently. Results: results/swm3/arch/confirm{pre,new}_r (compare.py confirmpre confirmnew).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
task="$1"; idx="$2"; arch="$3"; shift 3
C="--system swm_cl_nb --system.code-skills off --system.model ds-flash --system.learner-thinking on --system.max-tokens 8000 "
case "$task" in
  bsm) T="blind_spectrum_monitoring --schedule default --run-mode replicate --task.run-index $idx"; PRE="--system.block 2 --system.thinking off" ;;
  db)  T="database_exploration --schedule default --run-mode replicate --task.run-index $idx"; PRE="--system.thinking off" ;;
  *) echo "task: bsm | db" >&2; exit 2 ;;
esac
t0=$(date +%s)
for arm in pre new; do
  n="confirm${arm}_r"; mkdir -p "$SWM/results/swm3/arch/$n"
  if [ "$arm" = pre ]; then A="$PRE --system.cap-usd ${CAP_PRE:-0.55}"; else A="--system.arch=$arch --system.cap-usd ${CAP_NEW:-1.05} $*"; fi
  ( for try in 1 2; do
      "$HERE/run.sh" "$n" $T $C $A --system.run-id "arch_${n}_try$try" > "$SWM/results/swm3/arch/$n/run.log" 2>&1 && exit 0
      rm -rf "$SWM/results/swm3/arch/$n/clbench"
    done; exit 1 ) &
done
wait
echo "confirm: $(( $(date +%s) - t0 )) s wall"

#!/bin/bash
# experiments/swm3/arch/confirm2.sh <task: bsm|db> <run indices, e.g. "5 6"> <arch switches of the new arm> [extra args for BOTH arms]
# Round-2 confirmation (results/swm3/arch/PREREG.md, round 2): the current system (arch "") and the new arm on the
# task's full default schedule, one run per arm per permutation index, all runs started together. claude-haiku-5-5
# for executor and learner (ANTHROPIC_API_KEY of this shell). Results: results/swm3/arch/c2<task>{pre,new}_p<index>/
# (compare.py c2<task>pre c2<task>new pairs them by permutation).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
task="$1"; idxs="$2"; arch="$3"; shift 3
export ARCH_PROVIDER=anthropic
C="--system swm_cl_nb --system.code-skills off --system.model claude-haiku-5-5 --system.max-tokens 4096 --system.cap-usd ${CAP:-0.90}"
t0=$(date +%s)
for idx in $idxs; do
  case "$task" in
    bsm) T="blind_spectrum_monitoring --schedule default"; export ARCH_RUN_INDEX="$idx" ;;
    db)  T="database_exploration --schedule default --run-mode replicate --task.run-index $idx"; export ARCH_RUN_INDEX="" ;;
    *) echo "task: bsm | db" >&2; exit 2 ;;
  esac
  for arm in pre new; do
    n="${PREFIX:-c2}${task}${arm}_p${idx}"; mkdir -p "$SWM/results/swm3/arch/$n"
    if [ "$arm" = pre ]; then A=""; else A="--system.arch=$arch"; fi
    ( for try in 1 2 3; do   # a run that dies (provider error, persistent refusal) is started again from the beginning
        "$HERE/run.sh" "$n" $T $C $A "$@" --system.run-id "arch_${n}_try$try" > "$SWM/results/swm3/arch/$n/run.log" 2>&1 && exit 0
        rm -rf "$SWM/results/swm3/arch/$n/clbench"
      done; exit 1 ) &
    sleep 2
  done
done
wait
echo "confirm2 $task: $(( $(date +%s) - t0 )) s wall"

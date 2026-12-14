#!/bin/bash
# experiments/swm3/arch/arm.sh <name prefix> <task args, quoted> <run indices via ARCH_RUN_INDEX ("" = none), e.g. "5 6" or "-"> <arch> [extra system args]
# One extra arm on a default schedule (Haiku), one run per index, started together; a run that dies is restarted
# from the beginning (3 attempts). Results: results/swm3/arch/<prefix>_p<index>/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
pre="$1"; task="$2"; idxs="$3"; arch="$4"; shift 4
if [ "${ARM_MODEL:-haiku}" = "ds" ]; then   # round 4: deepseek-flash, executor thinking off, learner thinking on
  export ARCH_PROVIDER=deepseek
  C="--system swm_cl_nb --system.model ds-flash --system.thinking off --system.learner-thinking on --system.max-tokens 8000 --system.cap-usd ${CAP:-0.50} --system.arch=$arch"
else
  export ARCH_PROVIDER=anthropic
  C="--system swm_cl_nb --system.model claude-haiku-5-5 --system.max-tokens 4096 --system.cap-usd ${CAP:-0.90} --system.arch=$arch"
fi
for idx in $idxs; do
  n="${pre}_p${idx}"; mkdir -p "$SWM/results/swm3/arch/$n"
  ( [ "${USE_RUN_INDEX:-1}" = 1 ] && export ARCH_RUN_INDEX="$idx"
    for try in 1 2 3 ${TRIES:-}; do
      "$HERE/run.sh" "$n" $task $C "$@" --system.run-id "arch_${n}_try$try" > "$SWM/results/swm3/arch/$n/run.log" 2>&1 && exit 0
      # a run that stopped at its spend cap is NOT started again (it would get a fresh cap): its prefix is kept
      grep -q "BudgetExceeded\|reached its .*cap\|cap \$[0-9.]* reached" "$SWM/results/swm3/arch/$n/run.log" && exit 3
      rm -rf "$SWM/results/swm3/arch/$n/clbench"
    done; exit 1 ) &
  sleep 2
done
wait

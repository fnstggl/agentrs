#!/bin/bash
# experiments/swm3/arch/check.sh <arm name> <task: bsm|db> <arch switches ("" = current system; "plain" = no stores)> [extra clbench args]
# The fast ONLINE check: the arm is run on the three dev fixtures of the task CONCURRENTLY (three processes, pure
# Python, about 150 MB each; run_clb.py stops a run when the VM's available memory stays under 200 MB). An arm is run
# once and cached under results/swm3/arch/<arm>_<fixture>/; compare.py pairs any two arms fixture by fixture.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
arm="$1"; task="$2"; arch="$3"; shift 3
if [ "${ARCH_PROVIDER:-deepseek}" = "anthropic" ]; then   # round 2: executor and learner claude-haiku-5-5
  C="--system.code-skills off --system.model claude-haiku-5-5 --system.max-tokens 4096 --system.cap-usd ${CAP:-0.40}"
else
  C="--system.code-skills off --system.model ds-flash --system.thinking off --system.learner-thinking on --system.max-tokens 8000 --system.cap-usd ${CAP:-0.25}"
fi
if [ "$arch" = "plain" ]; then S="--system plain_cl"; else S="--system swm_cl_nb --system.arch=$arch"; fi
case "$task" in
  bsm) T=blind_spectrum_monitoring; F="arch_dev_a arch_dev_b arch_dev_c" ;;
  db)  T=database_exploration; F="${FIX:-arch_dev_1 arch_dev_2 arch_dev_3}" ;;   # FIX="arch_dev_4 arch_dev_5 arch_dev_6": three more repetitions
  drift) T=database_exploration; F="${FIX:-arch_drift_x1 arch_drift_y1 arch_drift_x2 arch_drift_y2}"   # our own migration, 5 + 5 questions
         export ARCH_DRIFTED_DB="${SWM_VM_HOME:-/home/$(id -un).guest}/swm/clb/arch_dev/products_arch_migrated.db" ;;
  *) echo "task: bsm | db | drift" >&2; exit 2 ;;
esac
t0=$(date +%s); pids=""
for f in $F; do
  n="${arm}_${f#arch_dev_}"; n="${n/arch_drift_/}"
  mkdir -p "$SWM/results/swm3/arch/$n"
  ( for try in 1 2 3; do   # a run that dies on a provider error is started again from the beginning
      "$HERE/run.sh" "$n" "$T" --schedule "$f" $S $C --system.run-id "arch_${n}" "$@" > "$SWM/results/swm3/arch/$n/run.log" 2>&1 && exit 0
      rm -rf "$SWM/results/swm3/arch/$n/clbench"
    done; exit 1 ) &
  pids="$pids $!"
done
rc=0; for p in $pids; do wait "$p" || rc=1; done
echo "check $arm ($task, arch='$arch'): $(( $(date +%s) - t0 )) s wall, exit $rc"
exit $rc

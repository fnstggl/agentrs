#!/usr/bin/env bash
# Launch retention chains in parallel (official Runner per phase). Each line: run_id method cap [extra args...]
# Usage: bash swm/experiments/slb_chain_suite.sh <chain scenarios, comma-separated> <suite_file> [--wait-offpeak]
# Logs: swm/results/slb_chain/<run_id>/stdout.log. Waits for every chain before exiting.
set -uo pipefail
cd "$(dirname "$0")/../.."
chain="${1//,/ }"; suite="$2"; wait_off="${3:-}"
py=/home/user/swm_ext/venvs/servelearn/bin/python
if [ "$wait_off" = "--wait-offpeak" ]; then
  # DeepSeek peak: 01:00-04:00 and 06:00-10:00 UTC, Mon-Fri
  while :; do
    h=$(date -u +%-H); dow=$(date -u +%u)
    if [ "$dow" -ge 6 ] || { [ "$h" -ge 4 ] && [ "$h" -lt 6 ]; } || [ "$h" -ge 10 ] || [ "$h" -lt 1 ]; then break; fi
    sleep 30
  done
fi
pids=()
while read -r run method cap rest; do
  [[ -z "${run:-}" || "$run" == \#* ]] && continue
  mkdir -p "swm/results/slb_chain/$run"
  PYTHONPATH=swm/src "$py" swm/experiments/run_slb_chain.py --chain $chain --method "$method" --run-id "$run" \
     --cap "$cap" --workers 6 $rest > "swm/results/slb_chain/$run/stdout.log" 2>&1 &
  pids+=($!)
  echo "$(date -u +%H:%M:%S) started $run ($method, cap \$$cap) pid $!"
  sleep 2
done < "$suite"
for p in "${pids[@]}"; do wait "$p"; echo "$(date -u +%H:%M:%S) pid $p exited $?"; done

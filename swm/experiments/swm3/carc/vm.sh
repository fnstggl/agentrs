#!/bin/bash
# experiments/swm3/carc/vm.sh <command...>   -- run a command inside the Colima VM with the Continual-ARC venv
# ($HOME/swm/carc on the VM; experiments/swm3/carc/setup_vm.sh). DEEPSEEK_API_KEY / ANTHROPIC_API_KEY, when set in this shell, are forwarded
# on ssh's stdin by scripts/vm/run.sh: never echoed, never on a command line. Calls go to the track's cost ledger.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="$vmhome/swm/carc/venv"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e DEEPSEEK_API_KEY -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    CONTINUAL_ARC_DATA="$vmhome/swm/carc/data" CARC_WORK="$vmhome/swm/runs/carc" "$@"

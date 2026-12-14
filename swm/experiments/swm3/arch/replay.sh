#!/bin/bash
# experiments/swm3/arch/replay.sh <arguments of replay.py> -- the offline learner replay inside the VM (key forwarded
# on stdin by scripts/vm/run.sh; never echoed, never on a command line).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
key="$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)"
export DEEPSEEK_API_KEY="$key"; unset key
export SWM_VM_FORWARD=""; export SWM_VM_VENV="${SWM_VM_HOME:-/home/$(id -un).guest}/swm/clb/venv"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e DEEPSEEK_API_KEY -- env \
    SWM_COST_LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}" \
    python "$SWM/experiments/swm3/arch/replay.py" "$@"

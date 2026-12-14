#!/bin/bash
# experiments/swm3/slbfix/replay.sh <replay.py arguments...>
# Offline replay (replay.py) in the Colima VM with the DeepSeek key handled as in experiments/swm3/full/live.sh:
# read from the credentials note, exported, forwarded on ssh's stdin by scripts/vm/run.sh; never echoed, never on a
# command line. Costs go to the track ledger.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
key="$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)"
[ -n "$key" ] || { echo "replay.sh: no key found" >&2; exit 2; }
export DEEPSEEK_API_KEY="$key"; unset key
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
cd "$SWM"
exec scripts/vm/run.sh -e SWM_VM_VENV -e DEEPSEEK_API_KEY -- env SWM_COST_LEDGER="$ledger" PYTHONPATH="$SWM/src" \
    python experiments/swm3/slbfix/replay.py "$@"

#!/bin/bash
# As experiments/swm3/slb/vm_slb.sh, but the runner and every module it imports come from the FROZEN source tree
# results/swm3/slb/p3x_slb_thick_frozen/swm (git HEAD 9f333c81c + the thick-skills changes only), so that edits
# made to the shared worktree while a run is in progress cannot reach it. The API key is read into the environment
# here (never echoed, never on a command line) and forwarded by scripts/vm/run.sh on ssh's stdin.
#
#   live_frozen.sh <name> <run.py command and arguments...>
set -euo pipefail
export DEEPSEEK_API_KEY=$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)
[ -n "$DEEPSEEK_API_KEY" ] || { echo "no key" >&2; exit 2; }
SWM=/Users/beckettzahedi/Projects/agentrs-swm3/swm
cd "$SWM"
name="$1"; shift
case "$name" in ""|*[!A-Za-z0-9_.-]*) echo "bad experiment name: $name" >&2; exit 2 ;; esac
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e DEEPSEEK_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    python results/swm3/slb/p3x_slb_thick_frozen/swm/experiments/swm3/slb/run.py "$@" \
    --out "results/swm3/slb/$name" --work "$vmhome/swm/runs/slb/$name"

#!/bin/bash
# Live launcher of the thick-skills runs: reads the API key into the environment (never echoed, never on a command
# line) and hands over to experiments/swm3/slb/vm_slb.sh, which forwards it on ssh's stdin.
#
#   results/swm3/slb/p3x_slb_thick_dev/live.sh <name> <run.py command and arguments...>
set -euo pipefail
export DEEPSEEK_API_KEY=$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)
[ -n "$DEEPSEEK_API_KEY" ] || { echo "no key" >&2; exit 2; }
cd /Users/beckettzahedi/Projects/agentrs-swm3/swm
exec experiments/swm3/slb/vm_slb.sh "$@"

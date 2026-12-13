#!/bin/bash
# experiments/swm3/policy/live.sh <experiment name> <run.py arguments...>
# Live SLB run through experiments/swm3/slb/vm_slb.sh with the DeepSeek key taken from the credentials note
# (exported here, forwarded on ssh's stdin by scripts/vm/run.sh; never echoed, never on a command line).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
key="$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)"
[ -n "$key" ] || { echo "live.sh: no key found" >&2; exit 2; }
export DEEPSEEK_API_KEY="$key"
unset key
exec "$HERE/../slb/vm_slb.sh" "$@"

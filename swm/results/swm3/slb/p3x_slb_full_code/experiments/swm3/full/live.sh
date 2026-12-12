#!/bin/bash
# experiments/swm3/full/live.sh <code dir> <experiment name> <run.py arguments...>
# A live SLB run from a FROZEN code snapshot (snapshot.sh): the snapshot's run.py with the snapshot's src first on
# the path; rows go to results/swm3/slb/<name>/ of this worktree, system roots to the VM's disk. The DeepSeek key
# is read here from the credentials note (exported, forwarded on ssh's stdin by scripts/vm/run.sh; never echoed,
# never on a command line). A stream's serving rows and the test rows are verified against nothing else: the
# snapshot's SHA256SUMS is checked before every invocation and a mismatch stops the run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
code="$1"; name="$2"; shift 2
case "$name" in ""|*[!A-Za-z0-9_.-]*) echo "live.sh: bad experiment name: $name" >&2; exit 2 ;; esac
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "live.sh: the code snapshot changed" >&2; exit 9; }
key="$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)"
[ -n "$key" ] || { echo "live.sh: no key found" >&2; exit 2; }
export DEEPSEEK_API_KEY="$key"
unset key
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e DEEPSEEK_API_KEY -- env SWM_COST_LEDGER="$ledger" PYTHONPATH="$code/src" \
    python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" --work "$vmhome/swm/runs/slb/$name"

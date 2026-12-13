#!/bin/bash
# experiments/swm3/clb/live.sh <name> <litellm cap USD (0: no litellm calls expected)> <arguments of `clbench run`...>
# A paid Continual Learning Bench run inside the Colima VM, with the benchmark's own environment ($HOME/swm/clb on
# the VM; experiments/swm3/clb/setup_vm.sh). ANTHROPIC_API_KEY is taken from this shell's environment and forwarded
# on ssh's stdin by scripts/vm/run.sh: never echoed, never on a command line. No DeepSeek key is forwarded.
# Results: results/swm3/clb/<name>/ of this worktree; our own client's calls go to the track's cost ledger.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
name="$1"; cap="$2"; shift 2
case "$name" in ""|*[!A-Za-z0-9_.-]*) echo "live.sh: bad run name: $name" >&2; exit 2 ;; esac
# Provider: CLB_PROVIDER=anthropic (default; ANTHROPIC_API_KEY from this shell) or deepseek (the key is read here
# from the credentials note; never echoed, never on a command line). Only that one key is forwarded.
if [ "${CLB_PROVIDER:-anthropic}" = "deepseek" ]; then
    key="$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)"
    [ -n "$key" ] || { echo "live.sh: no DeepSeek key found" >&2; exit 2; }
    export DEEPSEEK_API_KEY="$key"; unset key
    keyvar=DEEPSEEK_API_KEY
else
    [ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "live.sh: ANTHROPIC_API_KEY is not set in this shell" >&2; exit 2; }
    keyvar=ANTHROPIC_API_KEY
fi
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_FORWARD=""; export SWM_VM_VENV="$vmhome/swm/clb/venv"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e "$keyvar" -- env SWM_COST_LEDGER="$ledger" \
    HF_HUB_OFFLINE=1 LITELLM_TELEMETRY=False DO_NOT_TRACK=1 MSWEA_SILENT_STARTUP=1 \
    MSWEA_DOCKER_EXECUTABLE="$SWM/experiments/swm3/clb/docker_capped.sh" CLB_MIN_AVAILABLE_MB="${CLB_MIN_AVAILABLE_MB:-110}" \
    python "$SWM/experiments/swm3/clb/run_clb.py" --name "$name" --out "$SWM/results/swm3/clb/$name" --cap "$cap" -- "$@"

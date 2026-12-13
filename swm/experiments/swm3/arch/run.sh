#!/bin/bash
# experiments/swm3/arch/run.sh <name> <arguments of `clbench run` ...>
# One DeepSeek run of the CL-Bench adapter from THIS worktree inside the Colima VM; results in
# results/swm3/arch/<name>/ (traces git-ignored). The key is read from the credentials note and forwarded on ssh's
# stdin by scripts/vm/run.sh: never echoed, never on a command line.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
name="$1"; shift
case "$name" in ""|*[!A-Za-z0-9_.-]*) echo "run.sh: bad run name: $name" >&2; exit 2 ;; esac
# ARCH_PROVIDER=deepseek (default; key read from the credentials note) or anthropic (ANTHROPIC_API_KEY of this shell).
if [ "${ARCH_PROVIDER:-deepseek}" = "anthropic" ]; then
    [ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "run.sh: ANTHROPIC_API_KEY is not set in this shell" >&2; exit 2; }
    keyvar=ANTHROPIC_API_KEY
else
    key="$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)"
    [ -n "$key" ] || { echo "run.sh: no DeepSeek key found" >&2; exit 2; }
    export DEEPSEEK_API_KEY="$key"; unset key
    keyvar=DEEPSEEK_API_KEY
fi
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_FORWARD=""; export SWM_VM_VENV="$vmhome/swm/clb/venv"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e "$keyvar" -- env SWM_COST_LEDGER="$ledger" \
    ARCH_DRIFTED_DB="${ARCH_DRIFTED_DB:-}" ARCH_RUN_INDEX="${ARCH_RUN_INDEX:-}" MSWEA_SILENT_STARTUP=1 MSWEA_DOCKER_EXECUTABLE="$SWM/experiments/swm3/clb/docker_capped.sh" HF_HUB_OFFLINE=1 LITELLM_TELEMETRY=False DO_NOT_TRACK=1 CLB_MIN_AVAILABLE_MB="${CLB_MIN_AVAILABLE_MB:-200}" \
    python "$SWM/experiments/swm3/clb/run_clb.py" --name "$name" --out "$SWM/results/swm3/arch/$name" --cap 0 -- "$@"

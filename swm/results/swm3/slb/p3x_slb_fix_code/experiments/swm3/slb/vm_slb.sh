#!/bin/bash
# Run experiments/swm3/slb/run.py inside the Colima VM with the ServeLearnBench venv (~/swm/slb-venv in the VM).
#
#   experiments/swm3/slb/vm_slb.sh <name> <run.py command and arguments...>
#
# <name> names the experiment: rows, logs, plan and summary go to results/swm3/slb/<name>/ (this worktree, on the
# shared mount); system roots, snapshots and per-test copies go to ~/swm/runs/slb/<name>/ on the VM's local disk
# (git is ~10x slower on the mount). Both flags are added here; do not pass --out / --work.
#
# Live runs: export DEEPSEEK_API_KEY in the macOS shell first. scripts/vm/run.sh forwards it on ssh's stdin (-e);
# it never appears on a command line. Fake runs (--fake) need no key. The cost ledger is the track ledger
# (override: SWM_COST_LEDGER).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWM="$(cd "$HERE/../../.." && pwd)"
[ $# -ge 2 ] || { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
name="$1"; shift
case "$name" in ""|*[!A-Za-z0-9_.-]*) echo "vm_slb.sh: bad experiment name: $name" >&2; exit 2 ;; esac
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e DEEPSEEK_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    python experiments/swm3/slb/run.py "$@" --out "results/swm3/slb/$name" --work "$vmhome/swm/runs/slb/$name"

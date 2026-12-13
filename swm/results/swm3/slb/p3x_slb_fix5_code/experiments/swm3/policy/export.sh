#!/bin/bash
# experiments/swm3/policy/export.sh <experiment name> [arm tag, default R2P_r1]
# Copy the policy store of a learning system (VM disk) and of its window snapshots next to the result rows.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
name="$1"; tag="${2:-R2P_r1}"
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
"$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -- bash -c "set -e; src=$vmhome/swm/runs/slb/$name; out=results/swm3/slb/$name/policy_$tag; mkdir -p \$out; cp -r \$src/systems/$tag/policy/. \$out/; for w in \$src/snaps/$tag/w*/; do [ -d \$w/policy ] && mkdir -p \$out/snap_\$(basename \$w) && cp -r \$w/policy/. \$out/snap_\$(basename \$w)/; done; ls \$out"

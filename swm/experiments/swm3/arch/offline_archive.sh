#!/bin/bash
# experiments/swm3/arch/offline_archive.sh <arguments of offline_archive.py after the two databases> -- the offline
# archive check inside the VM against the benchmark's own two databases (read-only). The Anthropic key is forwarded
# on stdin by scripts/vm/run.sh: never echoed, never on a command line.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"; D="$vmhome/swm/clb/repo/data/database_exploration"
export SWM_VM_FORWARD=""; export SWM_VM_VENV="$vmhome/swm/clb/venv"
exec "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env \
    SWM_COST_LEDGER="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}" \
    python "$SWM/experiments/swm3/arch/offline_archive.py" --db-pre "$D/products.db" --db-post "$D/products_drifted.db" "$@"

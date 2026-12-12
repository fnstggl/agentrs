#!/bin/bash
# experiments/swm3/gen/fake.sh <code dir> <name> <run.py arguments...>
# run.py --fake from a frozen code snapshot inside the VM: scripted executor and learners, NO key is read or
# forwarded, no API call, no ledger row. Used for `plan` (window sizes) and for the mechanics dry run on a scenario
# before any paid call. Rows go to results/swm3/slb/<name>/ (name must start with p3x_slb_gen_fake_).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
code="$1"; name="$2"; shift 2
case "$name" in p3x_slb_gen_fake_*) ;; *) echo "fake.sh: name must start with p3x_slb_gen_fake_" >&2; exit 2 ;; esac
case "$name" in *[!A-Za-z0-9_.-]*) echo "fake.sh: bad name" >&2; exit 2 ;; esac
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "fake.sh: the code snapshot changed" >&2; exit 9; }
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
exec env -u DEEPSEEK_API_KEY SWM_VM_FORWARD="" "$SWM/scripts/vm/run.sh" -e SWM_VM_VENV -- env PYTHONPATH="$code/src" \
    python "$code/experiments/swm3/slb/run.py" "$@" --fake --run-id "$name" --out "results/swm3/slb/$name" --work "$vmhome/swm/runs/slb/$name"

#!/bin/bash
# experiments/swm3/clb/live_retry.sh <name> <max attempts> <run-id prefix> <arguments of `clbench run` ...>
# Runs live.sh; when a run ends with an error (in practice: a request the model's safeguard declined four times in a
# row, which the adapter does not work around), the WHOLE run is started again from the beginning, up to <max
# attempts>. A failed attempt is kept as results/swm3/clb/<name>_attempt<k>_failed. The memory stop (exit 75) is
# not retried.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
name="$1"; max="$2"; rid="$3"; shift 3
for k in $(seq 1 "$max"); do
    "$HERE/live.sh" "$name" 0 "$@" --system.run-id "${rid}_try$k"
    code=$?
    echo "live_retry: attempt $k of $name exited with $code"
    [ "$code" = 0 ] && exit 0
    rm -rf "$SWM/results/swm3/clb/${name}_attempt${k}_failed"
    mv "$SWM/results/swm3/clb/$name" "$SWM/results/swm3/clb/${name}_attempt${k}_failed" 2>/dev/null
    [ "$code" = 75 ] && exit 75
done
exit 1

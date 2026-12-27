#!/bin/bash
# Exports the code of the present commit and starts a worker on it. Later edits of the working tree cannot reach its runs; records go to the usual place.
#   freeze.sh DIRECTORY WORKER QUEUEFILE       (refuses when the research code differs from the commit)
set -e
ROOT=$(git rev-parse --show-toplevel); C=$(git -C "$ROOT" rev-parse --short=12 HEAD); D="$1/$C"
git -C "$ROOT" diff --quiet HEAD -- swm/src/swm2/investigation swm/experiments/swm3/investigation || { echo "the research code has changes that are not committed"; exit 1; }
if [ ! -d "$D" ]; then mkdir -p "$D"; git -C "$ROOT" archive "$C" swm/src swm/experiments/swm3 | tar -x -C "$D"; fi
export AGENTRS_ROOT="$ROOT" AGENTRS_ART="$ROOT/swm/results/swm3/investigation/artifacts" AGENTRS_QUEUE="$3" PYTHONPATH="$D/swm/src"
cd "$D/swm"
nohup /root/venv/bin/python -u experiments/swm3/investigation/crew.py "$2" > /dev/null 2>&1 &
echo "worker $2 on $C in $D, queue $3"

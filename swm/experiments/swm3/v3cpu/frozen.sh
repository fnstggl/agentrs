#!/bin/bash
# A checkout of its own for a campaign: the present commit of this branch with the owner's contract, so that later edits of the working tree cannot reach the runs.
#   frozen.sh DIRECTORY [COMMAND ...]      COMMAND runs there with results and trained networks in the usual place
set -e
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); D=$1; shift
REV=$(sed -n 's/^REV = "\(.*\)"/\1/p' "$ROOT/swm/src/swm2/v3cpu/pins.py"); B=$(git -C "$ROOT" branch --show-current)
if [ ! -d "$D" ]; then
  git clone -q --no-checkout --single-branch --no-tags --branch "$B" "file://$ROOT" "$D" --depth 1
  git -C "$D" fetch -q --no-tags --depth 1 --upload-pack 'git -c uploadpack.allowAnySHA1InWant=true upload-pack' "file://$ROOT" "$REV"
  git -C "$D" sparse-checkout set --no-cone /v3/ /AGENTS.md /CLAUDE.md /coordination/ /swm/src/ /swm/experiments/ /swm/results/swm3/v3cpu/
  git -C "$D" checkout -q "$B"
fi
[ $# -gt 0 ] || exit 0
export PYTHONPATH="$D/swm/src" OMP_NUM_THREADS=1 AGENTRS_ROOT="$ROOT" AGENTRS_ART="$ROOT/swm/results/swm3/investigation/artifacts" AGENTRS_V3_OUT="$ROOT/swm/results/swm3/v3cpu"
cd "$D/swm" && exec /root/venv/bin/python -W ignore -u experiments/swm3/v3cpu/launch.py "$@"

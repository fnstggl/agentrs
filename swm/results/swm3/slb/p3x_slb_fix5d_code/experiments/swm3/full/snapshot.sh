#!/bin/bash
# experiments/swm3/full/snapshot.sh [dest]: freeze the code a measurement runs on. Copies src/ and experiments/swm3/
# (no caches) to results/swm3/slb/p3x_slb_full_code (or dest) and writes SHA256SUMS over every copied file, so that
# edits to the working tree after this point (another agent works in src/swm2/policy) cannot change a running
# measurement. Refuses to overwrite an existing snapshot.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
dest="${1:-$SWM/results/swm3/slb/p3x_slb_full_code}"
[ -e "$dest" ] && { echo "snapshot exists: $dest" >&2; exit 2; }
mkdir -p "$dest/experiments"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '*.egg-info' "$SWM/src" "$dest/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude 'scratch' "$SWM/experiments/swm3" "$dest/experiments/"
( cd "$dest" && find src experiments -type f | LC_ALL=C sort | xargs shasum -a 256 > SHA256SUMS )
git -C "$SWM" rev-parse HEAD > "$dest/GIT_HEAD"
echo "snapshot $dest: $(wc -l < "$dest/SHA256SUMS") files, sums sha256 $(shasum -a 256 "$dest/SHA256SUMS" | cut -c1-16)"

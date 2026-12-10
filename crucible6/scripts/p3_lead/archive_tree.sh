#!/bin/bash
# Lossless per-run archive of /workspace/crucible6-runs/acceptance/E12 (D6-107/D6-109 procedure).
# For each top-level run directory: sha256 manifest -> tar|zstd -> stream-verify every file against the manifest
# (no missing, no extra, every hash equal) -> only then remove the original directory. Stops at the first failure.
set -euo pipefail
:
SRC=${1:?tree path}
DST=${SRC}.archives
VER="$(cd "$(dirname "$0")" && pwd)/verify_tar.py"
mkdir -p "$DST"
cd "$SRC"
for d in $(find . -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort); do
  [ -f "$DST/$d.DONE" ] && { echo "skip $d (done)"; continue; }
  echo "[$(date -u +%FT%TZ)] $d: manifest"
  find "$d" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$DST/$d.MANIFEST.sha256.tmp"
  mv "$DST/$d.MANIFEST.sha256.tmp" "$DST/$d.MANIFEST.sha256"
  echo "[$(date -u +%FT%TZ)] $d: archive"
  tar --sort=name -cf - "$d" | zstd -3 -T4 -q -o "$DST/$d.tar.zst.tmp"
  mv "$DST/$d.tar.zst.tmp" "$DST/$d.tar.zst"
  (cd "$DST" && sha256sum "$d.tar.zst" > "$d.tar.zst.sha256")
  echo "[$(date -u +%FT%TZ)] $d: verify"
  zstd -dc -q "$DST/$d.tar.zst" | python3 -I "$VER" "$DST/$d.MANIFEST.sha256"
  echo "[$(date -u +%FT%TZ)] $d: verified; removing original"
  rm -rf -- "$SRC/$d"
  date -u +%FT%TZ > "$DST/$d.DONE"
  df -BG --output=avail /workspace | tail -1
done
echo "[$(date -u +%FT%TZ)] all done"

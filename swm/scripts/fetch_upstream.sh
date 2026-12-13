#!/usr/bin/env bash
# Clone every upstream listed in third_party.lock at its pinned commit (public repos only).
# Usage: SWM_EXT=/path/to/ext bash swm/scripts/fetch_upstream.sh [name ...]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
ext="${SWM_EXT:-/home/user/swm_ext}"
mkdir -p "$ext"
grep -vE '^\s*(#|$)' "$here/third_party.lock" | while read -r name url commit _rest; do
  if [ "$#" -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "$name"; then continue; fi
  dir="$ext/$name"
  if [ ! -d "$dir/.git" ]; then git clone --quiet "$url" "$dir"; fi
  git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || git -C "$dir" fetch --quiet origin
  git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit"
  echo "$name @ $(git -C "$dir" rev-parse --short HEAD)"
done
# Benchmark venvs (see README.md): ServeLearnBench needs Python >= 3.12, AutomationBench 3.13.

#!/bin/bash
# kill LC batch runners (bash lc_batch.sh ...) and lc_cycle runs (python lc_cycle.py ...) whose arguments contain $1
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  mapfile -d '' -t argv < $p/cmdline 2>/dev/null || continue
  [ ${#argv[@]} -ge 2 ] || continue
  case "${argv[0]##*/}:${argv[1]##*/}" in
    python*:lc_cycle.py|bash:lc_batch.sh|xargs:*) ;;
    *) continue ;;
  esac
  printf '%s ' "${argv[@]}" | grep -q -- "$1" && kill $pid 2>/dev/null
done

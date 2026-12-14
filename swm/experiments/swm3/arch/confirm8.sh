#!/bin/bash
# experiments/swm3/arch/confirm8.sh <run indices, e.g. "14 15"> <arch switches of the new arm> [waves, default "a b c"]
# Round-8 confirmation (results/swm3/arch/PREREG.md, round 8): database_exploration, default schedule, the current
# system against the new arm, one run per arm per permutation index PER WAVE, the waves one after the other (four
# database runs at a time: each copies the database onto the VM disk). After a wave the temporary database copies
# that appeared during it are removed (only those: the list is taken before the wave). Results:
# results/swm3/arch/c9<wave>db{pre,new}_p<index>/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
idxs="$1"; arch="$2"; waves="${3:-a b c}"
export SWM_VM_FORWARD=""
for w in $waves; do
  before="$("$SWM/scripts/vm/run.sh" bash -c 'ls /tmp/tmp*.db 2>/dev/null | sort | tr "\n" " "' 2>/dev/null | tail -1)"
  PREFIX="c9$w" "$HERE/confirm2.sh" db "$idxs" "$arch" > "$SWM/results/swm3/arch/c9$w.log" 2>&1
  "$SWM/scripts/vm/run.sh" bash -c 'for f in /tmp/tmp*.db; do [ -e "$f" ] || continue; case " '"$before"' " in *" $f "*) ;; *) { ls -l /proc/[0-9]*/fd 2>/dev/null | grep -qF "$f"; } || rm -f "$f" ;; esac; done; df -h / | tail -1' >> "$SWM/results/swm3/arch/c9$w.log" 2>&1
  echo "wave $w done" >> "$SWM/results/swm3/arch/c9.done"
done
echo "all waves done" >> "$SWM/results/swm3/arch/c9.done"

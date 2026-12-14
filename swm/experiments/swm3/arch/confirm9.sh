#!/bin/bash
# experiments/swm3/arch/confirm9.sh <run indices, e.g. "16 17"> <arch switches of the new arm> [waves, default "a b c"]
# Round-9 confirmation (results/swm3/arch/PREREG.md, round 9): database_exploration, default schedule, the current
# system against the new arm, one run per arm per permutation index PER WAVE, the waves one after the other (four
# database runs at a time). The VM's load average is written to the wave log before and after each wave. After a
# wave the temporary database copies that appeared during it are removed (only those: the list is taken before the
# wave). Results: results/swm3/arch/${P9:-c10}<wave>db{pre,new}_p<index>/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"
idxs="$1"; arch="$2"; waves="${3:-a b c}"; P="${P9:-c10}"
export SWM_VM_FORWARD=""
for w in $waves; do
  log="$SWM/results/swm3/arch/$P$w.log"
  echo "load before: $(colima ssh -- cat /proc/loadavg)" > "$log"
  before="$("$SWM/scripts/vm/run.sh" bash -c 'ls /tmp/tmp*.db 2>/dev/null | sort | tr "\n" " "' 2>/dev/null | tail -1)"
  PREFIX="$P$w" "$HERE/confirm2.sh" db "$idxs" "$arch" >> "$log" 2>&1
  echo "load after: $(colima ssh -- cat /proc/loadavg)" >> "$log"
  "$SWM/scripts/vm/run.sh" bash -c 'for f in /tmp/tmp*.db; do [ -e "$f" ] || continue; case " '"$before"' " in *" $f "*) ;; *) { ls -l /proc/[0-9]*/fd 2>/dev/null | grep -qF "$f"; } || rm -f "$f" ;; esac; done; df -h / | tail -1' >> "$log" 2>&1
  echo "wave $w done" >> "$SWM/results/swm3/arch/$P.done"
done
echo "all waves done" >> "$SWM/results/swm3/arch/$P.done"

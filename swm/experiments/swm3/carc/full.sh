#!/bin/bash
# experiments/swm3/carc/full.sh <step> -- the full `arc2` seed-0 run (results/swm3/carc/PREREG.md, "Round 4"), from
# macOS; each step is ONE process in the Colima VM and is resumed (same run directory, `--resume`) when it stops on
# an API failure or the memory watchdog. Frozen tests run in parts of 25 instances (independent instances; a part
# is a whole round), so that a stop can never leave a biased subset.
#   ours | reset | seen <part 0-3> | ho <part 0-3>
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
R="experiments/swm3/carc/vm.sh python experiments/swm3/carc/run.py"
C="--config arc2 --seed 0 --unsealed --learner ens --model claude-haiku-5-5 --k 5 --min-agree 3 --max-calls 20 --max-buy 5 --max-tokens 16000 --resume"
E="--strong-model claude-opus-5-5 --esc-after 2 --esc-calls 3 --strong-max-tokens 12000"
go() {  # go <name> <command...>: run, and resume up to 8 times while the summary says it was stopped (not by a cap)
    local name=$1; shift
    for try in 1 2 3 4 5 6 7 8; do
        local t0; t0=$(date +%s)
        "$@"
        local st; st=$(python3 - "$name" "$t0" <<'PY'
import json, os, sys
p = f"results/swm3/carc/{sys.argv[1]}/summary.json"
if not os.path.exists(p) or os.path.getmtime(p) < int(sys.argv[2]):
    print("nosummary")
else:
    s = json.load(open(p)).get("stopped")
    print("done" if s is None else ("cap" if "cap" in s.lower() or "Budget" in s else "stopped"))
PY
)
        echo "== $name try $try: $st"
        [ "$st" = "done" ] || [ "$st" = "cap" ] && return 0
        sleep 60
    done
    return 1
}
case "${1:?step}" in
    ours)  go f200_ours  $R stream --name f200_ours  --arm ours  --cap 5.00 $C $E --strong-cap 6.00 ;;
    reset) go f200_reset $R stream --name f200_reset --arm reset --cap 9.00 $C ;;
    seen)  p=${2:?part}; go f200_seen_p$p $R test --name f200_seen_p$p --from f200_ours --test seen --arm ours \
               --offset $((25 * p)) --limit 25 --cap 1.00 $C $E --strong-cap 1.50 ;;
    ho)    p=${2:?part}; go f200_ho_p$p $R test --name f200_ho_p$p --from f200_ours --test held-out --arm ours \
               --offset $((25 * p)) --limit 25 --cap 2.00 $C $E --strong-cap 8.00 ;;
esac
echo "== step $* exit $?"

#!/bin/bash
# experiments/swm3/policy/measured.sh <experiment name> [windows, default 0]
# The pre-registered comparison (results/swm3/slb/p3x_slb_policy_PREREG.md): R0, R1, R2, R2P on banking_l1.
# Learning runs of the three learning arms in parallel, then the frozen tests, the runner's analysis, the policy
# export and the policy analysis. Resumable: re-running continues where a process stopped.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SWM="$(cd "$HERE/../../.." && pwd)"; cd "$SWM"
name="$1"; windows="${2:-0}"
common=(--scenario banking_l1 --windows "$windows" --no-skills --arms R0 R1 R2 "R2P=R2+policy_learning=true" --run-id "$name")
out="results/swm3/slb/$name"; mkdir -p "$out"
if [ ! -f "$out/code_sha256.txt" ]; then
    shasum -a 256 src/swm2/policy/*.py src/swm2/core/system.py src/swm2/knowledge/hygiene.py src/swm2/learner/tools.py \
        experiments/swm3/slb/run.py > "$out/code_sha256.txt"
fi
pids=()
for arm in R1 R2 R2P; do
    "$HERE/live.sh" "$name" learn --arm "$arm" "${common[@]}" --cap 0.45 > "$out/launch_learn_$arm.out" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "learning finished (worst exit $rc)"
[ "$rc" -eq 0 ] || exit "$rc"
"$HERE/live.sh" "$name" test "${common[@]}" --cap 0.30 > "$out/launch_test.out" 2>&1 || { echo "test phase exit $?"; exit 1; }
experiments/swm3/slb/vm_slb.sh "$name" analyze "${common[@]}" > "$out/analyze.out" 2>&1
"$HERE/export.sh" "$name" R2P_r1 > /dev/null 2>&1
python3 "$HERE/analyze.py" "$out" > "$out/policy_analysis.out" 2>&1
echo "measured run complete: $out"

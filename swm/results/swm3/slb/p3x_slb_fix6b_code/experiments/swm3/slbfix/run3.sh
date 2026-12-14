#!/bin/bash
# experiments/swm3/slbfix/run3.sh <code dir> <scenario> <name> <streams> <learn cap per stream> <test cap> [extra run.py args...]
# Round 4 (p3x_slb_fix5_*): claude-haiku-5-5 as executor and learner (run.py --provider anthropic), WINDOWS (env,
# default 0) of one permitted scenario, arm R2BS only (R1B is reused from round 2), <streams> fresh learning streams
# run concurrently, then the frozen test of every stream. The work directories are on the MOUNTED host path
# (<worktree>/../_runs/<name>; the VM's own disk is nearly full). A memory watchdog (every 30 s) stops the newest
# of THIS run's learn processes when the VM has less than 500 MB available; the launcher's resume loop restarts it. The key is taken from the environment (ANTHROPIC_API_KEY) and forwarded on
# ssh's stdin by scripts/vm/run.sh; never echoed, never on a command line. No DeepSeek key is forwarded.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
code="$1"; scenario="$2"; name="$3"; streams="$4"; lcap="$5"; tcap="$6"; shift 6
case "$scenario" in banking_l2|retail_l1|banking_l1) ;; *) echo "run3.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_fix5_*|p3x_slb_fix6_*) ;; *) echo "run3.sh: name must start with p3x_slb_fix5_ or p3x_slb_fix6_" >&2; exit 2 ;; esac
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "run3.sh: ANTHROPIC_API_KEY is not set" >&2; exit 2; }
( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) || { echo "run3.sh: the code snapshot changed" >&2; exit 9; }
KINDS='control.kinds=["constraint","pitfall","map_route","fact","prediction","source_hint","skill"]'
B="R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+$KINDS+l2_block_focus=true+l2_block_tokens=1400"
arms=("R2BS=$B+skills_auto=true+skills_thick=true+rules_guard=true${XPLORE:+\+rules_explore=true}")
larms="R2BS"
A=(--scenario "$scenario" --windows "${WINDOWS:-0}" --arms "${arms[@]}" --provider anthropic --model claude-haiku-5-5
   --learner-thinking --learner-max-tokens 16000 --reps "$streams" --run-id "$name" "$@")
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
run() { SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER="$ledger" \
    PYTHONPATH="$code/src" python "$code/experiments/swm3/slb/run.py" "$@" --out "results/swm3/slb/$name" \
    --work "$work" < /dev/null; }
work="$(cd .. && pwd)/_runs/$name"; mkdir -p "$work"
watchdog() { while sleep 30; do
    scripts/vm/run.sh -- bash -c 'a=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); if [ "$a" -lt 500 ]; then p=$(pgrep -n -f "run.py learn .*--run-id '"$name"'"); [ -n "$p" ] && kill "$p" && echo "watchdog: ${a} MB available, stopped $p"; fi' < /dev/null >> "/tmp/${name}/watchdog.out" 2>&1
  done; }
L="/tmp/${name}"; mkdir -p "$L"
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
watchdog & wd=$!; trap 'kill $wd 2>/dev/null' EXIT
learn() {   # <arm> <rep>
    local rc=1
    for attempt in 1 2 3 4; do
        run learn --arm "$1" --rep "$2" "${A[@]}" --cap "$lcap" > "$L/learn_$1_r$2_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1 r$2: cap reached"; return 3; }
        grep -q "reached its anthropic cap" "$L/learn_$1_r$2_$attempt.out" && { echo "learn $1 r$2: cap reached (in an episode)"; return 3; }
        echo "learn $1 r$2 exit $rc: resuming (attempt $attempt)"; sleep 15
    done
    return $rc
}
if [ "${SKIP_LEARN:-0}" != 1 ]; then
    pids=(); for x in $larms; do for ((r = 1; r <= streams; r++)); do learn "$x" "$r" & pids+=($!); done; done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ $bad -eq 0 ] || echo "$name: a learning stream did not complete (tests run on the snapshots that exist)"
fi
rc=1
if [ "${TEST_SHARDS:-1}" -gt 1 ]; then   # the test phase in parallel shards (the cap is per shard)
    for attempt in 1 2; do
        pids=(); for ((s = 0; s < TEST_SHARDS; s++)); do
            run test "${A[@]}" --cap "$tcap" --shard "$s" --nshards "$TEST_SHARDS" > "$L/test_${attempt}_s$s.out" 2>&1 & pids+=($!); done
        rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
        [ $rc -eq 0 ] && break
    done
else
for attempt in 1 2; do
    run test "${A[@]}" --cap "$tcap" > "$L/test_$attempt.out" 2>&1; rc=$?
    run test "${A[@]}" --cap "$tcap" >> "$L/test_$attempt.out" 2>&1; rc=$?
    [ $rc -eq 0 ] && break
done
fi
run analyze "${A[@]}" > "$L/analyze.out" 2>&1
echo "run $name done (test rc=$rc)"

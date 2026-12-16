#!/bin/bash
# experiments/swm3/synth/run_live.sh <scenario> <name> <streams> <learn cap per stream> <test cap per shard> [extra run.py args...]
# Arm R3P (swm2.synth.live: policy-program ensemble, decisions in code) on WINDOWS (env, default 0) of one permitted
# scenario: <streams> learning streams concurrently, then the frozen test of every stream in TEST_SHARDS shards.
#   MODE=live (default)  executor and proposer = MODEL on PROVIDER (default claude-haiku-5-5 on anthropic)
#   MODE=fakeexec        scripted ObedientSLBExecutor + the real proposer (zero executor cost); SHUFFLE=<seed>
#   MODE=fake            no model at all (plumbing)
#   ARMS="R3P" (default) or "R0": the plain agent on the same model, run as arm P0 = preset R1 with the notes
#                        switched off (the configuration of R0; R1 so that it has a serving stream and rows)
# Later confirmation on DeepSeek-flash (not run here):
#   PROVIDER=deepseek MODEL=ds-flash experiments/swm3/synth/run_live.sh banking_l2 p3x_slb_synth_ds_banking_l2_w0 3 1.00 0.30
# Work directories on the mounted host path (<worktree>/../_runs/<name>); memory watchdog as in slbfix/run3.sh; the
# key is forwarded by scripts/vm/run.sh on ssh's stdin, never echoed, never on a command line.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
scenario="$1"; name="$2"; streams="$3"; lcap="$4"; tcap="$5"; shift 5
case "$scenario" in banking_l2|retail_l1|banking_l1) ;; *) echo "run_live.sh: scenario not permitted" >&2; exit 2 ;; esac
case "$name" in p3x_slb_synth_*|p3x_slb_synth2_*|p3x_slb_synth3_*) ;; *) echo "run_live.sh: name must start with p3x_slb_synth_, p3x_slb_synth2_ or p3x_slb_synth3_" >&2; exit 2 ;; esac
mode="${MODE:-live}"; provider="${PROVIDER:-anthropic}"; model="${MODEL:-claude-haiku-5-5}"; armsel="${ARMS:-R3P}"
R3P='R3P=R2+l2=false+l3_every=0+procedures=false+experience_pipeline=false+control.kinds=["skill"]+skills_auto=true+skills_thick=true+synth=true'
R3P="$R3P${SYNTH_EXTRA:-}"   # e.g. SYNTH_EXTRA="+synth_close=true+synth_support_min=0+synth_folds=5+synth_first=1+synth_serve_min=10"
if [ "$armsel" = "R0" ]; then arms=("P0=R1+notes_memory=false"); larms="P0"; else arms=("$R3P"); larms="R3P"; fi
A=(--scenario "$scenario" --windows "${WINDOWS:-0}" --arms "${arms[@]}" --provider "$provider" --model "$model"
   --reps "$streams" --run-id "$name" "$@")
fwd=(); key=ANTHROPIC_API_KEY; [ "$provider" = deepseek ] && key=DEEPSEEK_API_KEY
case "$mode" in
  live) fwd=(-e "$key") ;;
  fakeexec) fwd=(-e "$key"); A+=(--fake-executor --no-skills ${SHUFFLE:+--shuffle "$SHUFFLE"}) ;;
  fake) A+=(--fake --no-skills) ;;
  *) echo "run_live.sh: MODE must be live, fakeexec or fake" >&2; exit 2 ;;
esac
if [ "$mode" != fake ]; then eval "[ -n \"\${$key:-}\" ]" || { echo "run_live.sh: $key is not set" >&2; exit 2; }; fi
vmhome="${SWM_VM_HOME:-/home/$(id -un).guest}"
export SWM_VM_VENV="${SWM_VM_VENV:-$vmhome/swm/slb-venv}"
ledger="${SWM_COST_LEDGER:-/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl}"
work="$(cd .. && pwd)/_runs/$name"; mkdir -p "$work"
# SWM_CODE=<frozen code snapshot made by experiments/swm3/full/snapshot.sh>: run.py and src are taken from the snapshot
# (as experiments/swm3/full/live.sh does); its SHA256SUMS is checked before EVERY invocation, a mismatch stops (exit 9).
code="${SWM_CODE:-}"; runpy="experiments/swm3/slb/run.py"; pp=()
if [ -n "$code" ]; then
    [ -f "$code/SHA256SUMS" ] || { echo "run_live.sh: no snapshot at $code" >&2; exit 2; }
    code="$(cd "$code" && pwd)"; runpy="$code/experiments/swm3/slb/run.py"; pp=(PYTHONPATH="$code/src")
fi
run() { if [ -n "$code" ]; then ( cd "$code" && shasum -a 256 -c SHA256SUMS --quiet ) >&2 || { echo "run_live.sh: the code snapshot changed" >&2; return 9; }; fi
    SWM_VM_FORWARD="" scripts/vm/run.sh -e SWM_VM_VENV ${fwd[@]+"${fwd[@]}"} -- env SWM_COST_LEDGER="$ledger" ${pp[@]+"${pp[@]}"} \
    python "$runpy" "$@" --out "results/swm3/slb/$name" --work "$work" < /dev/null; }
L="/tmp/${name}"; mkdir -p "$L"
watchdog() { while sleep 30; do
    scripts/vm/run.sh -- bash -c 'a=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); if [ "$a" -lt 500 ]; then p=$(pgrep -n -f "run.py learn .*--run-id '"$name"'"); [ -n "$p" ] && kill "$p" && echo "watchdog: ${a} MB available, stopped $p"; fi' < /dev/null >> "$L/watchdog.out" 2>&1
  done; }
run plan "${A[@]}" > "$L/plan.out" 2>&1 || { echo "plan failed"; tail -5 "$L/plan.out"; exit 1; }
watchdog & wd=$!; trap 'kill $wd 2>/dev/null' EXIT
learn() {   # <arm> <rep>
    local rc=1
    for attempt in 1 2 3 4 5; do
        run learn --arm "$1" --rep "$2" "${A[@]}" --cap "$lcap" > "$L/learn_$1_r$2_$attempt.out" 2>&1; rc=$?
        [ $rc -eq 0 ] && break
        [ $rc -eq 3 ] && { echo "learn $1 r$2: cap reached"; return 3; }
        grep -q "reached its anthropic cap" "$L/learn_$1_r$2_$attempt.out" && { echo "learn $1 r$2: cap reached (in an episode)"; return 3; }
        [ $rc -eq 9 ] && { echo "learn $1 r$2: code snapshot changed"; return 9; }
        echo "$(date -u +%FT%TZ) learn $1 r$2 exit $rc: resuming (attempt $attempt)" | tee -a "$L/RESUMES"; sleep 15
    done
    return $rc
}
if [ "${SKIP_LEARN:-0}" != 1 ] && [ -n "$larms" ]; then
    pids=(); for x in $larms; do for ((r = 1; r <= streams; r++)); do learn "$x" "$r" & pids+=($!); done; done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ $bad -eq 0 ] || echo "$name: a learning stream did not complete (tests run on the snapshots that exist)"
fi
shards="${TEST_SHARDS:-3}"; rc=1
if [ "${SKIP_TEST:-0}" != 1 ]; then
for attempt in 1 2 3; do
    pids=(); for ((s = 0; s < shards; s++)); do
        run test "${A[@]}" --cap "$tcap" --shard "$s" --nshards "$shards" > "$L/test_${attempt}_s$s.out" 2>&1 & pids+=($!); done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc -eq 0 ] && break
done
fi
run analyze "${A[@]}" > "$L/analyze.out" 2>&1
echo "run $name done (test rc=$rc)" | tee "$L/DONE"

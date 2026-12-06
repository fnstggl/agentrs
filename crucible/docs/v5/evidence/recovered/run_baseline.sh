#!/bin/bash
# Regression baseline of the recovered Crucible 5 tree (workstream C6-A). Usage, from crucible/:
#   docs/v5/evidence/recovered/run_baseline.sh nongate|gate <outdir> [extra pytest args / test ids...]
# CPU only (GPUs are reserved for other work by policy), private caches/ledgers so that
# concurrently running worktrees cannot leak state into this run.
set -u
MODE=$1; OUT=$2; shift 2
W=${C6A_WORK:-/workspace/crucible6-work/tmp-a}
. /workspace/agentrs-wt-c6/crucible6/docs/env/env.sh
# CPUs: the first runs (non-gate, gate pass 1, 3 reruns) used 24-111 with 24/20/4 workers; from 2026-12-06 04:45Z the
# machine owner restricted this work to CPUs 80-111 (56-79 are hyperthread siblings of the live CAM cores 0-23,
# 24-55 belong to a registered experiment) and at most 12 xdist workers.
export CRUCIBLE_CPUS=${C6A_CPUS:-80-111}
mkdir -p "$W/tmp" "${C6A_CACHE:-$W/cache}" "$W/sealed" "$W/slots" "$OUT"
chmod 1777 "$W/tmp"; chmod 755 "$W"
export TMPDIR=$W/tmp                                    # world-traversable (jail / postgres fixture, DEF-P-16)
export CRUCIBLE_CACHE=${C6A_CACHE:-$W/cache}            # private meter memo / embed caches (fresh per rerun)
export CRUCIBLE_SEALED_DIR=$W/sealed CRUCIBLE_LOCKED_LOG=$W/sealed/locked_test_access.jsonl
export CRUCIBLE_SLOTS_DIR=$W/slots                      # private slot ledger
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu CRUCIBLE_ENCODER_DEVICE=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1   # one thread per worker
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
unset CRUCIBLE_RECORD_ACCEPTANCE CRUCIBLE_V5_RUN_ID CRUCIBLE_V5_EVIDENCE_OUT
NW=${C6A_WORKERS:-12}; TO=${C6A_TIMEOUT:-900}
HERE=$(cd "$(dirname "$0")" && pwd)
case $MODE in
  nongate) SEL=(tests --ignore=tests/v5) ;;
  # gate tests: every test's timeout capped at C6A_CAP s (plugin c6a_cap.py, also caps declared multi-hour budgets);
  # tests declaring >= 30 h (multi-day benchmark suites / long runs, GPU grants) are deselected and recorded not run
  gate)    export PYTHONPATH=src:$HERE C6A_CAP=${C6A_CAP:-900}
           SEL=(-p c6a_cap tests/v5)
           while read -r nid; do SEL+=(--deselect "$nid"); done < <(python3 -c "import json,sys; d=json.load(open('$HERE/gate_declared_timeouts.json')); [print(k) for k,v in sorted(d.items()) if (v['declared_timeout'] or 0) >= 108000]") ;;
  ids)     export PYTHONPATH=src:$HERE C6A_CAP=${C6A_CAP:-900}; SEL=(-p c6a_cap) ;;   # explicit test ids as extra args
esac
{ echo "# $(date -u +%FT%TZ) commit $(git rev-parse HEAD) mode=$MODE workers=$NW timeout=$TO"; echo "# args: ${SEL[*]} $*"; } > "$OUT/run.meta"
taskset -c "$CRUCIBLE_CPUS" python -m pytest -p no:cacheprovider -q -rfEs --durations=60 \
    -n "$NW" --dist ${C6A_DIST:-loadfile} --timeout "$TO" --junitxml="$OUT/junit.xml" "${SEL[@]}" "$@" > "$OUT/pytest.log" 2>&1
rc=$?
echo "# $(date -u +%FT%TZ) exit $rc" >> "$OUT/run.meta"
exit $rc

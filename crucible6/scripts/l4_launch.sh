#!/bin/bash
# L4-T registered training (DO NOT RUN before the lead confirms registration).
#   bash crucible6/scripts/l4_launch.sh sources   # phase 1: the 5 source and 5 SHUF source runs (level 0, 50M each)
#   bash crucible6/scripts/l4_launch.sh targets   # phase 2, only after every phase-1 run has finished
# Three lanes of 8 CPUs inside EL's CPUs (28-39, 80-91), 4 XLA host devices x 2 threads per process (the L4 pilot's
# layout). Every process runs under taskset; each lane runs its queue serially. Resumable: re-running a phase resumes
# every run from its newest checkpoint (finished seeds and milestones are skipped). Afterwards (evaluator role):
# l4_seal.py mint, then l4_score.py (see docs/status/EL_L4_entry.json "procedure").
set -u
PHASE=${1:-}
if env | grep -qi salt; then echo "refusing: a salt-like environment variable is set" >&2; exit 1; fi
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain -- src scripts)" ]; then echo "refusing: src/ or scripts/ are dirty" >&2; exit 1; fi
if [ -e /root/.crucible6_sealed/l4 ]; then echo "refusing: the L4 sealed directory exists" >&2; exit 1; fi
ROOT=/workspace/crucible6-runs/l4
mkdir -p "$ROOT"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
LANE_A=28-35
LANE_B=36-39,80-83
LANE_C=84-91
ID=L4-T-L0toL1-ppo_rnn-intake-v1
SRC="--train-only --level 0 --mode intake --learner ppo_rnn --level-train-worlds 1024 --agent-steps 50000000 \
--devices 4 --workers 8 --ckpt-every 5"
src() {      # name extra-flags experiment-id seeds...   -> one l1_run.py command line
  local NAME=$1 EXTRA=$2 EID=$3; shift 3
  echo "mkdir -p $ROOT/$NAME && $PY -u scripts/l1_run.py $SRC $EXTRA --experiment-id $EID --seeds $* \
--run-id l4t-$NAME --out $ROOT/$NAME >> $ROOT/$NAME/run.log 2>&1"
}
tgt() {      # arm out-name sources seeds...              -> one l4_target.py command line
  local ARM=$1 NAME=$2 SOURCES=$3; shift 3
  echo "mkdir -p $ROOT/$NAME && $PY -u scripts/l4_target.py --arm $ARM --devices 4 --source $SOURCES --seeds $* \
--out $ROOT/$NAME >> $ROOT/$NAME/run.log 2>&1"
}
lane() {     # name cpus command...                       -> the commands run serially under taskset
  local NAME=$1 CPUS=$2; shift 2
  local Q=""
  for c in "$@"; do Q="$Q${Q:+ && }$c"; done
  nohup taskset -c "$CPUS" bash -c "$Q" >> "$ROOT/lane-$NAME.log" 2>&1 &
  echo "lane $NAME on CPUs $CPUS (pid $!): $*" | tee -a "$ROOT/launch.log"
}
finished() { $PY -c "import json,sys; sys.exit(0 if 'finished' in json.load(open('$1/manifest.json')) else 1)" \
               2>/dev/null; }
case "$PHASE" in
  sources)
    lane A "$LANE_A" "$(src src-A "" $ID/source 20 21 22)" "$(src shuf-C --shuffle-feedback $ID/source-shuf 24)"
    lane B "$LANE_B" "$(src src-B "" $ID/source 23 24)" "$(src shuf-B --shuffle-feedback $ID/source-shuf 20 21)"
    lane C "$LANE_C" "$(src shuf-A --shuffle-feedback $ID/source-shuf 22 23)"
    ;;
  targets)
    for d in src-A src-B shuf-A shuf-B shuf-C; do
      finished "$ROOT/$d" || { echo "refusing: $ROOT/$d has not finished" >&2; exit 1; }
    done
    S="$ROOT/src-A $ROOT/src-B"
    H="$ROOT/shuf-A $ROOT/shuf-B $ROOT/shuf-C"
    lane A "$LANE_A" "$(tgt l1ref t-l1ref-20 "$S" 20)" "$(tgt permft t-permft "$S" 20 21 22 23 24)"
    lane B "$LANE_B" "$(tgt l1ref t-l1ref-21 "$S" 21)" "$(tgt shufft t-shufft "$H" 20 21 22 23 24)"
    lane C "$LANE_C" "$(tgt ptft t-ptft "$S" 20 21 22 23 24)" "$(tgt scratch t-scratch "$S" 20 21 22 23 24)"
    ;;
  *) echo "usage: $0 sources|targets" >&2; exit 2 ;;
esac

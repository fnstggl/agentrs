#!/bin/bash
# Evaluate every pilot run at its family's COMMON checkpoint (the largest update count every channel / nochannel run
# of the family reached; matched compute between C0 and C5) and at its final checkpoint. 2 CPUs per evaluation.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
RUNS=/workspace/crucible6-runs/m3-pilots/runs
CPUS=(${EVAL_CPUS:-24-25 26-27 28-29 30-31 32-33 34-35 36-37 38-39 80-81 82-83 84-85 86-87})
N=${#CPUS[@]}
WHICH=${1:-common}
i=0
for fam in F2_assay_novice F1_scout_forager; do
  common=$($PY - "$RUNS" "$fam" <<'PYEOF'
import sys, pathlib, re
runs, fam = pathlib.Path(sys.argv[1]), sys.argv[2]
best = None
for d in runs.glob(f"{fam}-L0-*channel-s?"):
    if not d.is_dir():
        continue
    us = {int(re.findall(r"ckpt_(\d+)", p.name)[0]) for p in d.glob("ckpt_*.msgpack")}
    best = us if best is None else best & us
print(max(best) if best else 0)
PYEOF
)
  echo "$fam common checkpoint: $common"
  for d in $RUNS/$fam-L0-*-s?; do
    [ -d "$d" ] || continue
    if [ "$WHICH" = common ]; then ck=$(printf "ckpt_%05d" $common); [ -f "$d/$ck.msgpack" ] || ck=final; else ck=final; fi
    taskset -c ${CPUS[$((i % N))]} $PY scripts/m3_pilot.py eval --run $d --ckpt $ck --episodes 2 > $d.eval_$ck.log 2>&1 &
    i=$((i+1))
    if [ $((i % N)) = 0 ]; then wait; fi
  done
done
wait

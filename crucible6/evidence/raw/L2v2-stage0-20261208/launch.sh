#!/bin/bash
# L2 v2 stage 0 (EL_L2v2_proposal.md section 5, frozen at 373ba7a41; D6-85 GO). DEVELOPMENT DATA ONLY.
# C1 on CPUs 40-47, C2 on CPUs 48-55; 4 XLA devices x 2 threads each; fresh worktree at 771a1a438.
set -u
W=/workspace/agentrs-wt-c6-l2v2/crucible6
R=/workspace/crucible6-runs/l2v2-stage0
REC=$W/evidence/raw/L2-CD-filter-20261208/filter_record.json
cd $W
if [ -n "$(git status --porcelain -- src scripts)" ]; then echo "refusing: dirty tree" >&2; exit 1; fi
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
PY=/workspace/venvs/crucible/bin/python
COMMON="--family M4-thermal-L2 --arm predictive --seed 0 --updates 730 --pred-stride 4 --sym-silence-bias 20 \
--pool-select $REC --pool-split train --chunk 10 --ckpt-every 50 --devices 4 --workers 8"
nohup taskset -c 40-47 $PY -u scripts/l2_train.py $COMMON --out $R/C1 > $R/C1.stdout 2>&1 &
echo "C1 pid $! on 40-47 at $(date -u +%H:%M:%SZ)"
nohup taskset -c 48-55 $PY -u scripts/l2_train.py $COMMON --count-bonus --out $R/C2 > $R/C2.stdout 2>&1 &
echo "C2 pid $! on 48-55 at $(date -u +%H:%M:%SZ)"

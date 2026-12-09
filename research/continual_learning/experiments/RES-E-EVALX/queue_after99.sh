#!/bin/bash
# waits for the CPU-99 queue, then runs tests/test_mech.py and the clr.evalx cross-check on CPU 99
cd /workspace/agentrs-wt-clr/research/continual_learning
while kill -0 1922144 2>/dev/null; do sleep 10; done
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 99 /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests/test_mech.py > results/RES-E/logs/tests.log 2>&1
taskset -c 99 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-E-EVALX/manifest.json --results results/RES-E/EVALX > results/RES-E/logs/evalx.log 2>&1
echo AFTER99_DONE >> results/RES-E/logs/evalx.log

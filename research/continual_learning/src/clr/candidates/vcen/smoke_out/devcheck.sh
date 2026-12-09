#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
S=src/clr/candidates/vcen/smoke_out/devcheck_inprocess.py
for kw in '{"D_rf": 128, "b0": 1e-6}' '{"D_rf": 128, "b0": 0.01}' '{"D_rf": 128, "b0": 1e-6, "routability": "off"}' '{"D_rf": 128, "b0": 0.01, "routability": "off"}'; do
  taskset -c 49 /workspace/venvs/clr/bin/python $S E-B4 v1 0 "$kw" | cut -c1-700
done
taskset -c 49 /workspace/venvs/clr/bin/python $S E-B1 v0p 0 '{"D_rf": 128, "b0": 1e-6}' | cut -c1-500
taskset -c 49 /workspace/venvs/clr/bin/python $S E-B1 v1 0 '{"D_rf": 128, "b0": 1e-6}' | cut -c1-700
echo DEVCHECK_DONE

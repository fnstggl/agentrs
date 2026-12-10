#!/bin/bash
cd /workspace/agentrs-wt-clr/research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
PY=/workspace/venvs/clr/bin/python
while ! grep -q EGL_BATCH2_DONE dni/teams/D/runs/calib_egl2.log; do sleep 20; done
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl_r2 --seeds 0 1 2 3 4
echo EGL_BATCH3_DONE
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl_nodefer --seeds 0 1 2 3 4 --tag _v2
echo EGL_BATCH3B_DONE
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --preset noisy --seeds 0 1 2
echo EGL_BATCH3C_DONE
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm eglg --preset scrambled --seeds 0 1 2 3 4
echo EGL_BATCH3D_DONE
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl_mem3k --preset shuffled --seeds 0 1 2 3 4
echo EGL_BATCH3E_DONE
taskset -c 55 $PY -m dni.teams.D.run_t2 --arm egl --preset big --seeds 0 1 2
echo EGL_BATCH3F_DONE

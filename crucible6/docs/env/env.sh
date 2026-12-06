# Crucible reproducible environment: source this file in the shell where you want to use it:
#
#     . /workspace/crucible6-work/env.sh
#
# It only exports variables in the current shell. It does not modify /venv/main, ~/.bashrc, /workspace/.env or any
# other global configuration, and it does not run `activate`. Open a new shell (or run `exec bash`) to undo it.
# Details: /workspace/crucible6-work/REPRODUCIBILITY_ENV.md

# ---- interpreter / venv (Python 3.12.16, uv-managed standalone CPython under /workspace/venvs/.python)
export CRUCIBLE_VENV=/workspace/venvs/crucible
export VIRTUAL_ENV="$CRUCIBLE_VENV"          # makes `uv pip ...` target this venv, NOT /venv/main
export PATH="$CRUCIBLE_VENV/bin:/usr/lib/postgresql/16/bin:$PATH"
unset PYTHONHOME

# ---- source tree: crucible is NOT installed into the venv (no editable install); put its src on PYTHONPATH per
# command, from the checkout you want to run, e.g.
#     cd /workspace/agentrs-wt-c5recovered/crucible && PYTHONPATH=src python -m pytest -q tests/...
# (tests/conftest.py also inserts src/ itself). Add PYTHONDONTWRITEBYTECODE=1 and `-p no:cacheprovider` to leave a
# shared checkout untouched.
export CRUCIBLE_SRC_HINT=/workspace/agentrs-wt-c5recovered/crucible/src

# ---- models and data
export HF_HOME=/workspace/.hf_home                   # pinned snapshots under $HF_HOME/hub
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"         # code loads with local_files_only; set 0 only to fetch more
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export CRUCIBLE_DATA=/workspace/data/crucible        # calibration datasets (crucible.calibration.datasets)
export CRUCIBLE_KEYS=/root/.crucible_keys            # pseudonym salts (NEW keys, see REPRODUCIBILITY_ENV.md)
export CRUCIBLE_PG_BIN=/usr/lib/postgresql/16/bin    # tests/pg_fixture.py (initdb/pg_ctl in a temp dir)
export PLAYWRIGHT_BROWSERS_PATH=/workspace/venvs/ms-playwright   # Chromium build v1117 for playwright 1.44.0

# ---- no GPU (GPUs on this machine belong to CAM)
export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export CRUCIBLE_ENCODER_DEVICE=cpu

# ---- thread caps (cores 0-23 are reserved for live CAM)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export CRUCIBLE_CPUS="${CRUCIBLE_CPUS:-24-111}"
# Run every compute command through `crun` so it stays off cores 0-23, e.g. `crun python -m pytest -q tests/x.py`.
# XLA (jax) sizes its CPU thread pool from the CPU affinity mask, not OMP_NUM_THREADS: for a strict 8-thread jax run
# use a narrower mask, e.g. `CRUCIBLE_CPUS=24-31 crun python train.py`.
crun() { taskset -c "$CRUCIBLE_CPUS" "$@"; }

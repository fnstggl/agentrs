# Crucible 6.0 reproducibility

## Environment (status: being provisioned, M0)
* Dedicated venv: `/workspace/venvs/crucible` (never /venv/main, never CAM venvs). Activation and pinned versions:
  `/workspace/crucible6-work/env.sh`, `/workspace/crucible6-work/requirements-crucible-venv.txt` (copied into this
  directory as `requirements-crucible-venv.txt` once provisioning completes).
* CPU only: `CUDA_VISIBLE_DEVICES=""`, every job under `taskset -c 24-111`, thread caps (OMP/MKL/XLA) per job.
* JAX CPU; x64 enabled inside `crucible6.jaxb` only.

## Running
```bash
cd crucible6 && PYTHONPATH=src python -m pytest -q tests
```

## Experiments
Every experiment is registered in `EXPERIMENT_REGISTRY.json` before it runs; raw outputs go to durable storage with
checksums and a committed manifest (never only /tmp). Large checkpoints are not pushed to GitHub.

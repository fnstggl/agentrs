"""camrehab — CPU-sized research copy of CAM Live's learning stack (REHAB-A, CLR session 2).

Built on audit/scripts/cam_baseline_probe.py. CAM modules are imported from the byte-identical research copy
``camlive_c8db8c48a`` (same repository, pinned fork c8db8c48a); nothing here imports or touches live CAM.
Interface: cam_rehab/A/INTERFACE.md. Nothing in this package is deployed.
"""
import os as _os

import torch as _torch

if "CAMREHAB_THREADS" in _os.environ:
    _torch.set_num_threads(int(_os.environ["CAMREHAB_THREADS"]))
else:
    _torch.set_num_threads(1)

__all__ = ["model", "store", "learner", "agents", "envs", "harness", "metrics"]

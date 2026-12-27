"""Batched engine for the nested learning processes: every tensor carries a researcher dimension and a problem dimension. Track A, random initialisation only."""
import os

if os.environ.get("FLEET_GB"):                                                               # a job may not take more device memory than it declared to the queue (jobs.py)
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.5, float(os.environ["FLEET_GB"]) - 0.6) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))

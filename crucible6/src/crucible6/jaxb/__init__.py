"""Batched JAX backend (workstream M): `step` / `batch_step` / `rollout` / `batch_rollout`, bit-identical to
`crucible6.ref.step` (INTERFACE_CONTRACTS 3.3). Importing this package enables JAX x64 (int64 tick and ledgers);
grid fields stay int32. Params layout (padding of reactions/sources to cfg maxima): see layout.py and README.md.
"""
import jax

jax.config.update("jax_enable_x64", True)

from .core import batch_rollout, batch_step, rollout, step  # noqa: E402,F401
from .layout import (broadcast, pad_params, params_to_jax, r_max, s_max, stack, state_to_jax,  # noqa: E402,F401
                     to_jax, to_numpy, unpad_params, unstack, with_noise_key)

__all__ = ["step", "batch_step", "rollout", "batch_rollout", "to_jax", "to_numpy", "stack", "unstack", "broadcast",
           "pad_params", "unpad_params", "params_to_jax", "state_to_jax", "r_max", "s_max", "with_noise_key"]

"""Schema-conforming hand-built states and params (zero-filled), for tests and diagnostics only.

`blank_state(cfg)` / `blank_params(cfg, n_reactions, n_sources)` return numpy dicts with exactly the fields, dtypes
and shapes of schema.state_fields / schema.param_fields; tests then set the few cells and agents they need.
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..config import WorldConfig


def blank_state(cfg: WorldConfig) -> dict:
    st = {name: np.zeros(shape, dtype=dtype) for name, dtype, shape in schema.state_fields(cfg)}
    st["agent_alive"][:] = 1
    st["agent_energy"][:] = cfg.agent_energy_init
    st["agent_last_action"][:] = schema.A_WAIT
    st["agent_last_ok"][:] = 1
    # distinct default positions along the diagonal (tests override them)
    for i in range(cfg.n_agents):
        st["agent_pos"][i] = (i % cfg.height, (2 * i) % cfg.width)
    return st


def blank_params(cfg: WorldConfig, n_reactions: int | None = None, n_sources: int | None = None) -> dict:
    R = cfg.chemistry.n_reactions if n_reactions is None else n_reactions
    S = cfg.n_sources if n_sources is None else n_sources
    p = {name: np.zeros(shape, dtype=dtype) for name, dtype, shape in schema.param_fields(cfg, R, S)}
    p["species_mass"][:] = 1
    p["rx_catalyst"][:] = -1
    p["terrain_cond"][:] = (8, 1, 12)
    return p

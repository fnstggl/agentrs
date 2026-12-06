"""Contract v2 (INTERFACE_CONTRACTS_v2.md + lead rulings L1-L15) as jaxb reads it: config, action ids, fields.

The code-level v2 contract is staged by workstream CD in `crucible6.gen.schema2` until the lead moves it into
`config.py` / `schema.py`; jaxb reads every v2 name through this module only, so that move is a change here alone.
Readings shared with ref v2 (CD's step2 docstring): L6 uses `species_excitability` and `ex_threshold_base`; L1 contact
input weight 1 with `>=`; L5 firing cost 1 into ledger_energy_out; L2 DETACH refund with cap; integrity runs in every
v2 world; disabled layers are charged and fail (L12); EXEC fails in jaxb (L11: VM worlds are rejected).
"""
from __future__ import annotations

import dataclasses

from .. import config as _config
from ..config import WorldConfig
from ..gen import schema2 as _s2

M2Config = getattr(_config, "M2Config", _s2.M2Config)
m2_of = _s2.m2_of
v1_n_actions = _s2.v1_n_actions
a_attach, a_detach, a_push, a_activate, a_mark, a_exec = (_s2.a_attach, _s2.a_detach, _s2.a_push, _s2.a_activate,
                                                          _s2.a_mark, _s2.a_exec)
n_actions = _s2.n_actions
action_cost_table = _s2.action_cost_table
state_fields = _s2.state_fields
param_fields = _s2.param_fields
event_fields = _s2.event_fields
V2_SPECIES_PARAMS = _s2.V2_SPECIES_PARAMS
V2_SCALAR_PARAMS = _s2.V2_SCALAR_PARAMS
EX_FIRE_COST = _s2.EX_FIRE_COST
COND_PARAM = "rx_cond"            # L15 condition bytecode (D2, contract amendment v2.1)


def is_v2(cfg) -> bool:
    return m2_of(cfg) is not None


def make_cfg(m2=None, **kw) -> WorldConfig:
    """A world config: plain WorldConfig for v1 (m2 None), the contract's v2 config otherwise."""
    if "m2" in {f.name for f in dataclasses.fields(WorldConfig)}:
        return WorldConfig(m2=m2, **kw)
    if m2 is None:
        return WorldConfig(**kw)
    return _s2.WorldConfigV2(m2=m2, **kw)

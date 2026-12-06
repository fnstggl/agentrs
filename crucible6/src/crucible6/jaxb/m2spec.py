"""Contract v2 (INTERFACE_CONTRACTS_v2.md + lead rulings) as jaxb reads it: config, action ids, fields.

Source of truth: `crucible6.config` (M2Config, WorldConfig.m2) and `crucible6.schema` (v2 fields appended to
state_fields / param_fields / event_fields for v2 worlds, v2 action ids, action costs). jaxb reads every v2 name
through this module. Readings shared with ref v2: L6 uses `species_excitability` and `ex_threshold_base`; L1 contact
input weight 1 with `>=`; L5 firing cost 1 into ledger_energy_out; L2 DETACH refund with cap; integrity runs in every
v2 world; disabled layers are charged and fail (L12); EXEC fails in jaxb (L11: VM worlds are rejected).
"""
from __future__ import annotations

import dataclasses

from .. import schema as _schema
from ..config import M2Config, WorldConfig  # noqa: F401

v1_n_actions = _schema.v1_n_actions
a_attach, a_detach, a_push, a_activate, a_mark, a_exec = (_schema.a_attach, _schema.a_detach, _schema.a_push,
                                                          _schema.a_activate, _schema.a_mark, _schema.a_exec)
n_actions = _schema.n_actions
action_cost_table = _schema.action_cost_table
state_fields = _schema.state_fields
param_fields = _schema.param_fields
event_fields = _schema.event_fields
V2_SPECIES_PARAMS = _schema.V2_SPECIES_PARAMS
V2_SCALAR_PARAMS = _schema.V2_SCALAR_PARAMS
EX_FIRE_COST = _schema.EX_FIRE_COST
COND_PARAM = "rx_cond"            # L15 condition bytecode (D2, contract amendment v2.1)


def m2_of(cfg):
    return getattr(cfg, "m2", None)


def is_v2(cfg) -> bool:
    return m2_of(cfg) is not None


def v1_cfg(cfg) -> WorldConfig:
    """The v1 config of a world (m2, m3, m4 dropped): its schema fields are the v1 prefix of the v2 / v3 / v4
    fields."""
    drop = {k: None for k in ("m2", "m3", "m4") if getattr(cfg, k, None) is not None}
    return dataclasses.replace(cfg, **drop) if drop else cfg


def v2_cfg(cfg) -> WorldConfig:
    """The v2 base config of a world (m3 and m4 dropped): its schema fields are the v2 prefix of the v3 / v4
    fields."""
    drop = {k: None for k in ("m3", "m4") if getattr(cfg, k, None) is not None}
    return dataclasses.replace(cfg, **drop) if drop else cfg


def make_cfg(m2=None, **kw) -> WorldConfig:
    """A world config (m2 None: v1 world; set: v2 world). Note: schema's v2 helpers re-exported here (n_actions,
    fields, costs) include the v3 additions on a v3 config; use v2_cfg(cfg) for the v2 base."""
    return WorldConfig(m2=m2, **kw)

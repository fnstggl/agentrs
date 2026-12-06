"""Contract v3 (INTERFACE_CONTRACTS_v3.md + lead rulings M1-M14) as jaxb reads it: config, action ids, fields.

Source of truth: `crucible6.config` (M3Config, SensorProfile, WorldConfig.m3) and `crucible6.schema` (v3-aware:
state/param/event fields, action ids and costs include the v3 additions on a v3 config). jaxb reads every v3 name
through this module.
"""
from __future__ import annotations

from .. import schema as _schema
from ..config import M3Config, SensorProfile, WorldConfig  # noqa: F401

bandwidth = _schema.utter_bandwidth          # B of agent_utter / events utter (0 in emit mode)
base_n_actions = _schema.base_n_actions      # c: the v1 / v2 action count (TRANSFER ids follow)
a_transfer_m = _schema.a_transfer_m
a_transfer_e = _schema.a_transfer_e
n_actions = _schema.n_actions
action_cost_table = _schema.action_cost_table
state_fields = _schema.state_fields
param_fields = _schema.param_fields
event_fields = _schema.event_fields


def m3_of(cfg):
    return getattr(cfg, "m3", None)


def is_v3(cfg) -> bool:
    return m3_of(cfg) is not None


def parallel(cfg) -> bool:
    m3 = m3_of(cfg)
    return m3 is not None and m3.channel == "parallel"


def n_profiles(cfg) -> int:
    return len(m3_of(cfg).profiles)


def respawn_energy(cfg) -> int:
    m3 = m3_of(cfg)
    return cfg.agent_energy_init if m3.respawn_energy is None else int(m3.respawn_energy)


def profile_messages(cfg) -> tuple:
    return tuple(bool(pr.messages) for pr in m3_of(cfg).profiles)


def make_cfg(m2=None, m3=None, **kw) -> WorldConfig:
    return WorldConfig(m2=m2, m3=m3, **kw)

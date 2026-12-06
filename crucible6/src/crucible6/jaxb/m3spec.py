"""Contract v3 (INTERFACE_CONTRACTS_v3.md + lead rulings M1-M11) as jaxb reads it: config, action ids, fields.

Source: the staged v3 contract code of workstream CD, `crucible6.gen.schema3` (SensorProfile, M3Config,
WorldConfigV3, v3 fields, TRANSFER ids/costs), until the lead moves it into config/schema; jaxb reads every v3 name
through this module, so that move is a change here only.
"""
from __future__ import annotations

import dataclasses

from ..config import WorldConfig
from ..gen import schema3 as _s3

M3Config = _s3.M3Config
SensorProfile = _s3.SensorProfile
m3_of = _s3.m3_of
bandwidth = _s3.bandwidth
base_n_actions = _s3.base_n_actions
a_transfer_m = _s3.a_transfer_m
a_transfer_e = _s3.a_transfer_e
n_actions = _s3.n_actions
state_fields = _s3.state_fields
param_fields = _s3.param_fields
event_fields = _s3.event_fields
n_profiles = _s3.n_profiles
respawn_energy = _s3.respawn_energy


def is_v3(cfg) -> bool:
    return m3_of(cfg) is not None


def parallel(cfg) -> bool:
    m3 = m3_of(cfg)
    return m3 is not None and m3.channel == "parallel"


def action_cost_table(cfg) -> list[int]:
    return [_s3.action_cost(cfg, a) for a in range(n_actions(cfg))]


def profile_messages(cfg) -> tuple:
    return tuple(bool(pr.messages) for pr in m3_of(cfg).profiles)


def make_cfg(m2=None, m3=None, **kw) -> WorldConfig:
    """v1/v2 configs are plain WorldConfig; a v3 config is the staged WorldConfigV3 (until WorldConfig has m3)."""
    if "m3" in {f.name for f in dataclasses.fields(WorldConfig)}:
        return WorldConfig(m2=m2, m3=m3, **kw)
    if m3 is None:
        return WorldConfig(m2=m2, **kw)
    return _s3.WorldConfigV3(m2=m2, m3=m3, **kw)

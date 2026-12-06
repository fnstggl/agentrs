"""Contract v3 (INTERFACE_CONTRACTS_v3.md + lead rulings M1-M11) as jaxb reads it: config, action ids, fields.

PROVISIONAL until the code-level v3 contract exists (workstream CD stages it in `crucible6.gen.schema3`; the lead then
moves it into config/schema). This module transcribes the contract tables; every name is the contract's name, and
jaxb reads v3 names only through here, so switching to the staged/lead versions is a change in this file alone.
When `crucible6.config.M3Config` / `crucible6.gen.schema3` exist they take precedence.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from .. import config as _config
from .. import schema as _schema
from ..config import WorldConfig

try:                                                   # CD's staged v3 contract code, when it lands
    from ..gen import schema3 as _s3                   # noqa: F401
except ImportError:                                    # pragma: no cover - until c6/cd lands
    _s3 = None


@dataclass(frozen=True)
class SensorProfileStandIn:
    """Contract v3 4.1. Default: the v2 observation (radius = view // 2 when None, everything visible)."""
    radius: int | None = None
    species_visible: object = None          # None (all), tuple of species, or "draw"
    heat: bool = True
    excitation: bool = True
    bonds: bool = True
    marks: bool = True
    agents: bool = True
    messages: bool = True
    compass: bool = False
    assay: bool = False


@dataclass(frozen=True)
class M3ConfigStandIn:
    """Contract v3 section 2 with rulings M1 (parallel channel default), M2 (rock blocks utterances: line_of_sight),
    M3 (no voice id), M6 (pooled PUSH in v3 worlds), M7 (respawn energy ledgered)."""
    channel: str = "parallel"               # "parallel" | "emit"
    bandwidth: int = 2                      # B
    comm_range: int = 3                     # Chebyshev radius, -1 = unlimited
    utter_cost: int = 1
    line_of_sight: bool = True              # M2
    hear_far: object = None                 # auto
    profiles: tuple = (SensorProfileStandIn(),)
    agent_profile: tuple | None = None      # profile index per slot (None: all 0)
    obs_profile_id: bool = True
    transfer: bool = True
    transfer_energy: int = 16
    transfer_cost: int = 1
    push_pool: bool = True
    teams: tuple | None = None
    respawn: bool = False
    respawn_delay: int = 32
    respawn_energy: int | None = None       # None: agent_energy_init
    placement: str = "random"
    boulder_fraction: float = 0.0
    boulder_mass_range: tuple = (900, 1500)
    profile_species_frac: float = 1.0


M3Config = getattr(_config, "M3Config", None) or (getattr(_s3, "M3Config", None) if _s3 else None) or M3ConfigStandIn
SensorProfile = (getattr(_config, "SensorProfile", None) or (getattr(_s3, "SensorProfile", None) if _s3 else None)
                 or SensorProfileStandIn)


@dataclass(frozen=True)
class WorldConfigV3StandIn(WorldConfig):
    """WorldConfig + the v3 field `m3` (contract v3 section 0), until config.WorldConfig has it."""
    m3: object = None


def make_cfg(m2=None, m3=None, **kw) -> WorldConfig:
    names = {f.name for f in dataclasses.fields(WorldConfig)}
    if "m3" in names:
        return WorldConfig(m2=m2, m3=m3, **kw)
    if m3 is None:
        return WorldConfig(m2=m2, **kw)
    return WorldConfigV3StandIn(m2=m2, m3=m3, **kw)


def m3_of(cfg):
    return getattr(cfg, "m3", None)


def is_v3(cfg) -> bool:
    return m3_of(cfg) is not None


def parallel(cfg) -> bool:
    m3 = m3_of(cfg)
    return m3 is not None and m3.channel == "parallel"


def bandwidth(cfg) -> int:
    """B of the utterance array (0 in emit mode)."""
    return int(m3_of(cfg).bandwidth) if parallel(cfg) else 0


# ---------------------------------------------------------------- actions (v3 3.3: appended after the base ids)
def base_n_actions(cfg) -> int:
    return _schema.n_actions(cfg)            # v1 or v2 count (schema knows m2)


def a_transfer_m(cfg, k: int) -> int:
    return base_n_actions(cfg) + k


def a_transfer_e(cfg) -> int:
    return base_n_actions(cfg) + cfg.chemistry.n_species


def n_actions(cfg) -> int:
    if not is_v3(cfg):
        return base_n_actions(cfg)
    return base_n_actions(cfg) + cfg.chemistry.n_species + 1


def action_cost_table(cfg) -> list[int]:
    base = list(_schema.action_cost_table(cfg))
    if not is_v3(cfg):
        return base
    m3 = m3_of(cfg)
    if m3.channel == "emit":                 # 3.5: EMIT(s) costs utter_cost in emit mode
        e0 = _schema.a_emit(cfg, 0)
        for s in range(cfg.n_symbols):
            base[e0 + s] = m3.utter_cost
    return base + [m3.transfer_cost] * (cfg.chemistry.n_species + 1)


# ---------------------------------------------------------------- fields (v3 3.1, 3.2, 3.10: appended)
def state_fields(cfg):
    f = _schema.state_fields(cfg)
    if not is_v3(cfg) or any(n == "agent_utter" for n, _, _ in f):
        return f
    A = cfg.n_agents
    return f + [("agent_utter", "int32", (A, bandwidth(cfg))), ("agent_recv_energy", "int32", (A,)),
                ("agent_recv_units", "int32", (A,)), ("agent_respawn", "int32", (A,))]


def n_profiles(cfg) -> int:
    return len(m3_of(cfg).profiles)


def param_fields(cfg, n_reactions: int, n_sources: int):
    f = _schema.param_fields(cfg, n_reactions, n_sources)
    if not is_v3(cfg) or any(n == "agent_profile" for n, _, _ in f):
        return f
    return f + [("profile_species_mask", "int32", (n_profiles(cfg), cfg.chemistry.n_species)),
                ("agent_profile", "int32", (cfg.n_agents,))]


def profile_messages(cfg) -> tuple:
    """Per profile: does the body hear messages (4.1 `messages`)."""
    return tuple(bool(getattr(pr, "messages", True)) for pr in m3_of(cfg).profiles)

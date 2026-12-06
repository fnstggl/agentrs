"""Contract v3 configuration and schema additions (INTERFACE_CONTRACTS_v3 sections 0, 2, 3.1-3.3, 3.10, 4.1; lead
rulings M1-M11), STAGED here by workstream CD.

``config.py`` / ``schema.py`` are lead-owned; the exact patch is in docs/status/CD.json "schema3_patch_for_lead".
gen and ref read every v3 name through this module. Once the patch is applied (``config.M3Config`` exists) the
block at the end of this module turns it into a thin re-export of config / schema, so applying the patch needs no
change to gen or ref (verified: identical v1 / v2 / v3 trajectories and the owned test suite with and without it).

* ``SensorProfile`` (4.1) and ``M3Config`` (section 2 with M1 parallel channel, M2 line of sight, M3 no voice id,
  M5 assay as a declared profile capability, M6 pooled PUSH, M7 explicit respawn source, M8 shared alphabet).
* ``WorldConfigV3``: WorldConfig plus ``m3: M3Config | None = None`` (JSON omits ``m3`` when None, so v1/v2 worlds keep
  their spec hashes; with m3 set the hash prefix is ``crucible6/world/v3/``).
* v3 state / param / event fields (appended after the base v1 or v2 ones), TRANSFER action ids and costs, decode,
  action_factors, hidden params.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

from .. import config as _config
from .. import schema
from ..config import M2Config, WorldConfig

SCHEMA_VERSION_V3 = 3


@dataclass(frozen=True)
class SensorProfile:
    """What a body senses (v3 4.1). radius <= view // 2; species_visible None (all), a tuple of species indices, or
    "draw" (the generator draws round(profile_species_frac * K) species per world into profile_species_mask)."""
    radius: int | None = None          # None = view // 2
    species_visible: object = None
    heat: bool = True
    excitation: bool = True
    bonds: bool = True
    marks: bool = True
    agents: bool = True
    messages: bool = True
    compass: bool = False
    assay: bool = False                # M5: an optional, declared body capability


@dataclass(frozen=True)
class M3Config:
    channel: str = "parallel"          # M1: "parallel" (default) or "emit" (control)
    bandwidth: int = 2                 # B symbols per tick per agent (parallel; 1..4)
    comm_range: int = 3                # Chebyshev radius; -1 = unlimited
    utter_cost: int = 1                # energy per non-silent symbol (heat at the speaker's cell)
    line_of_sight: bool = True         # M2: rock on the Bresenham line between sender and receiver blocks
    voice_id: bool = False             # M3: no fixed voice id by default (observation-side; declared experiments)
    hear_far: str = "auto"
    profiles: tuple = (SensorProfile(),)
    agent_profile: tuple | None = None  # profile index per slot (None = all 0)
    obs_profile_id: bool = True
    transfer: bool = True
    transfer_energy: int = 16
    transfer_cost: int = 1
    push_pool: bool = True             # M6: pooled PUSH (v3 worlds with m2.push only)
    teams: tuple | None = None         # team id per slot (signal / evaluation only; never observed)
    respawn: bool = False              # [OPT] population turnover (3.9)
    respawn_delay: int = 32
    respawn_energy: int | None = None  # None = agent_energy_init; M7: booked in ledger_energy_in
    placement: str = "random"          # "random" or "split" (profiles start in disjoint vertical bands)
    boulder_fraction: float = 0.0      # [OPT] generator: loose heavy matter needing pooled force
    boulder_mass_range: tuple = (900, 1500)
    profile_species_frac: float = 1.0
    shared_alphabet: bool = True       # M8: marks and speech share one alphabet (n_marks raised to S by families)

    @classmethod
    def from_dict(cls, d: dict) -> "M3Config":
        d = dict(d)
        if "profiles" in d:
            d["profiles"] = tuple(SensorProfile(**{k: tuple(v) if isinstance(v, list) else v for k, v in p.items()})
                                  for p in d["profiles"])
        return cls(**{k: tuple(v) if isinstance(v, list) and k != "profiles" else v for k, v in d.items()})


def emit_control(**kw) -> M3Config:
    """The section 0 reduction configuration: emit channel, comm_range = view // 2 (caller supplies), one default
    profile, no pooled push, no respawn."""
    base = dict(channel="emit", bandwidth=1, push_pool=False, respawn=False)
    base.update(kw)
    return M3Config(**base)


@dataclass(frozen=True)
class WorldConfigV3(WorldConfig):
    """Staging stand-in for WorldConfig with the v3 field (section 0)."""
    m3: M3Config | None = None

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        if d.get("m2") is None:
            d.pop("m2", None)
        if d.get("m3") is None:
            d.pop("m3", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    @property
    def schema_version(self) -> int:
        return SCHEMA_VERSION_V3 if self.m3 is not None else WorldConfig.schema_version.fget(self)

    def spec_hash(self, seed: int) -> str:
        h = hashlib.sha256()
        h.update(f"crucible6/world/v{self.schema_version}/".encode())
        h.update(self.to_json().encode())
        h.update(f"/seed={int(seed) & 0xFFFFFFFF}".encode())
        return h.hexdigest()

    @property
    def n_actions(self) -> int:
        return n_actions(self)

    @classmethod
    def from_json(cls, text: str) -> "WorldConfigV3":
        d = json.loads(text)
        m3 = d.pop("m3", None)
        base = WorldConfig.from_json(json.dumps(d))
        return cls(**{f.name: getattr(base, f.name) for f in dataclasses.fields(WorldConfig)},
                   m3=M3Config.from_dict(m3) if m3 is not None else None)


def m3_of(cfg) -> M3Config | None:
    return getattr(cfg, "m3", None)


def v3_config(m3: M3Config | None = None, **kw) -> WorldConfigV3:
    return WorldConfigV3(m3=m3 if m3 is not None else M3Config(), **kw)


# ---------------------------------------------------------------- derived config quantities
def bandwidth(cfg) -> int:
    """B of the state/event layout: 0 in emit mode."""
    m3 = m3_of(cfg)
    return 0 if m3 is None or m3.channel == "emit" else int(m3.bandwidth)


def n_profiles(cfg) -> int:
    return len(m3_of(cfg).profiles)


def agent_profiles(cfg) -> list[int]:
    m3 = m3_of(cfg)
    ap = m3.agent_profile
    return [0] * cfg.n_agents if ap is None else [int(x) for x in ap]


def profile_radius(cfg, p: int) -> int:
    r = m3_of(cfg).profiles[p].radius
    return cfg.view // 2 if r is None else min(int(r), cfg.view // 2)


def respawn_energy(cfg) -> int:
    m3 = m3_of(cfg)
    return cfg.agent_energy_init if m3.respawn_energy is None else int(m3.respawn_energy)


def teams(cfg) -> list[int]:
    t = m3_of(cfg).teams
    return [0] * cfg.n_agents if t is None else [int(x) for x in t]


# ---------------------------------------------------------------- actions (3.3)
def base_n_actions(cfg) -> int:
    """c: the base (v1 or v2) n_actions."""
    return schema.n_actions(cfg)


def a_transfer_m(cfg, k: int) -> int:
    return base_n_actions(cfg) + k


def a_transfer_e(cfg) -> int:
    return base_n_actions(cfg) + cfg.chemistry.n_species


def n_actions(cfg) -> int:
    return base_n_actions(cfg) + (cfg.chemistry.n_species + 1 if m3_of(cfg) is not None else 0)


def decode(cfg, a: int) -> tuple[str, int]:
    c = base_n_actions(cfg)
    K = cfg.chemistry.n_species
    if m3_of(cfg) is not None and c <= a < c + K + 1:
        return ("TRANSFER_M", a - c) if a < c + K else ("TRANSFER_E", 0)
    return schema.decode_action(cfg, a)


def action_factors(cfg) -> list[tuple[str, int]]:
    return [decode(cfg, a) for a in range(n_actions(cfg))]


def action_cost(cfg, a: int) -> int:
    m3 = m3_of(cfg)
    kind, _ = decode(cfg, a)
    if m3 is not None and kind in ("TRANSFER_M", "TRANSFER_E"):
        return m3.transfer_cost
    if m3 is not None and kind == "EMIT" and m3.channel == "emit":
        return m3.utter_cost                   # 3.5: emit mode charges utter_cost for EMIT
    return schema.action_cost(cfg, a)


ACTION_TYPES = schema.ACTION_TYPES + ("TRANSFER_M", "TRANSFER_E")


# ---------------------------------------------------------------- fields (3.1, 3.2, 3.10)
def state_fields(cfg) -> list[tuple[str, str, tuple]]:
    out = schema.state_fields(cfg)
    if m3_of(cfg) is None:
        return out
    A, B = cfg.n_agents, bandwidth(cfg)
    return out + [
        ("agent_utter", "int32", (A, B)),       # the utterance sent during the last tick (0 = silent, s + 1)
        ("agent_recv_energy", "int32", (A,)),   # energy received by TRANSFER_E during the last tick
        ("agent_recv_units", "int32", (A,)),    # matter units received by TRANSFER_M during the last tick
        ("agent_respawn", "int32", (A,)),       # ticks until a dead slot respawns (0 otherwise)
    ]


def param_fields(cfg, n_reactions: int, n_sources: int) -> list[tuple[str, str, tuple]]:
    out = schema.param_fields(cfg, n_reactions, n_sources)
    if m3_of(cfg) is None:
        return out
    return out + [("profile_species_mask", "int32", (n_profiles(cfg), cfg.chemistry.n_species)),
                  ("agent_profile", "int32", (cfg.n_agents,))]


V3_HIDDEN_PARAMS = ("profile_species_mask",)
HIDDEN_PARAMS_V3 = tuple(schema.HIDDEN_PARAMS) + V3_HIDDEN_PARAMS


def event_fields(cfg, n_reactions: int) -> list[tuple[str, str, tuple]]:
    out = schema.event_fields(cfg, n_reactions)
    if m3_of(cfg) is None:
        return out
    A, B = cfg.n_agents, bandwidth(cfg)
    return out + [("utter", "int32", (A, B)), ("heard_count", "int32", (A,)), ("transfer_e", "int32", (A,)),
                  ("transfer_units", "int32", (A,)), ("push_group", "int32", (A,)), ("born", "int32", (A,))]


# ---------------------------------------------------------------- once config / schema carry v3 (lead patch applied)
if hasattr(_config, "M3Config"):
    from ..config import SCHEMA_VERSION_V3, M3Config, SensorProfile  # noqa: F811
    WorldConfigV3 = WorldConfig                                           # noqa: F811
    emit_control = M3Config.emit_control                                  # noqa: F811
    bandwidth = schema.utter_bandwidth                                    # noqa: F811
    base_n_actions = schema.base_n_actions                                # noqa: F811
    a_transfer_m, a_transfer_e = schema.a_transfer_m, schema.a_transfer_e  # noqa: F811
    n_actions, decode, action_cost = schema.n_actions, schema.decode_action, schema.action_cost  # noqa: F811
    action_factors, ACTION_TYPES = schema.action_factors, schema.ACTION_TYPES  # noqa: F811
    state_fields, param_fields, event_fields = schema.state_fields, schema.param_fields, schema.event_fields  # noqa
    V3_HIDDEN_PARAMS, HIDDEN_PARAMS_V3 = schema.V3_PARAMS, schema.HIDDEN_PARAMS  # noqa: F811

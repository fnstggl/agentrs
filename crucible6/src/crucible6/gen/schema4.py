"""Contract v4 configuration and schema additions (INTERFACE_CONTRACTS_v4 sections 0, 2, 3.1-3.3, 3.6, 3.9, 4.2;
lead rulings N1-N14), STAGED here by workstream CD.

``config.py`` / ``schema.py`` / ``kernel/canon.py`` are lead-owned; the exact patch is in docs/status/CD.json
"schema4_patch_for_lead" (with its sha256). gen and ref read every v4 name through this module. Once the patch is
applied (``config.M4Config`` exists) the block at the end of this module turns it into a thin re-export of config /
schema, so applying the patch needs no change to gen or ref.

* ``M4Config`` (section 2; N1 noise as an [OPT] field ``measure_noise``, off by default) plus the generator knobs of
  sections 4.2 / 4.3 (``mech_split``, ``ident_*``), ``MechSplit`` (4.2).
* ``SensorProfile4``: SensorProfile plus ``instruments: bool = True`` (section 2). The JSON of a profile omits
  ``instruments`` when True, so every v3 config keeps its JSON and spec hash.
* ``WorldConfigV4``: WorldConfig plus ``m4: M4Config | None = None`` (JSON omits ``m4`` when None; with m4 set the
  hash prefix is ``crucible6/world/v4/``). A v4 world needs m2 and m3 (section 0); records need m2.marks.
* v4 state / event fields appended after the v3 ones (no new params), MEASURE(q) / INSCRIBE / READ / VERIFY ids
  after d = the v3 n_actions, decode, action_factors, costs, observation layout names (3.6).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

from .. import config as _config
from .. import schema
from ..config import M2Config, M3Config, SensorProfile, WorldConfig
from . import schema3

SCHEMA_VERSION_V4 = 4
MECH_LEVELS = ("skeleton", "ops", "shape", "exact", "network")
CLAIM_SCHEMAS = ("none", "c6claim/1")


@dataclass(frozen=True)
class SensorProfile4(SensorProfile):
    """SensorProfile (v3 4.1) plus the v4 body flag ``instruments`` (MEASURE needs it; section 2). Staging only:
    equal to a plain SensorProfile with the same fields when instruments is True (as after the patch, where the
    flag is a SensorProfile field)."""
    instruments: bool = True

    def __eq__(self, other):
        if isinstance(other, SensorProfile):
            return all(getattr(self, f.name) == getattr(other, f.name, True) for f in dataclasses.fields(self))
        return NotImplemented

    def __hash__(self):
        base = tuple(getattr(self, f.name) for f in dataclasses.fields(SensorProfile))
        return hash(base if self.instruments else base + (False,))


@dataclass(frozen=True)
class MechSplit:
    """4.2: a condition is in part "A" or "B" by ``sha256(salt || canonical_form_level(condition))[0] & 1``
    (level "network": the world's ``law.network_fingerprint``). ``salt_id`` names a salt held by the evaluator
    (gen.mechsplit.register_salt; ids starting with "public:" have a published derived salt, for tests and
    unsealed experiments)."""
    salt_id: str
    part: str = "A"
    level: str = "skeleton"

    def __post_init__(self):
        if self.part not in ("A", "B"):
            raise ValueError("MechSplit.part must be 'A' or 'B'")
        if self.level not in MECH_LEVELS:
            raise ValueError(f"MechSplit.level must be one of {MECH_LEVELS}")


@dataclass(frozen=True)
class M4Config:
    """Contract v4 section 2 with rulings N1-N3 (frozen; part of world identity)."""
    instruments: bool = True          # MEASURE(q) available (bodies also need SensorProfile.instruments)
    records: bool = True              # INSCRIBE / READ, record storage and the speech FIFO
    record_len: int = 16              # L_rec (N3: int32 [H, W, L_rec])
    measure_cost: int = 1
    inscribe_cost: int = 1            # base cost; INSCRIBE also pays inscribe_cost per non-blank symbol written
    read_cost: int = 1
    formal_bridge: bool = False       # [OPT] VERIFY (5.8); dropped from M4 by N10 (VERIFY is charged and fails)
    verify_step_cost: int = 1         # [OPT] energy per kernel step; also VERIFY's action cost (reading V4-3)
    verify_budget: int = 4096
    thm_max: int = 256
    claim_schema: str = "none"        # "none" (strict Track A) or "c6claim/1" (Track B, declared)
    measure_noise: int = 0            # N1 [OPT]: MEASURE adds a uniform integer in [-n, n]; 0 = exact (default).
    #                                   n > 0: keyed by the run's noise key (step noise_key=...), never the world
    #                                   seed; the key is a run secret, not world identity (C6-ISO-15)
    # generator knobs (sections 4.2, 4.3; staged here, see contract_issues_v4 V4-1)
    mech_split: tuple = ()            # MechSplit constraints every generated condition (or network) must meet
    ident_k: int = 0                  # N13 identifiability gate: alternatives per target (families: 4; 0 = off)
    ident_ticks: int = 192            # T_id: total experiment ticks per target (trials of 48 ticks)
    ident_energy: int = 1200          # E_id: total energy the experimenter may spend per target
    ident_targets: int = 1            # targets per world (hash-ordered reactions); 0 = every reaction

    def __post_init__(self):
        if self.claim_schema not in CLAIM_SCHEMAS:
            raise ValueError(f"claim_schema must be one of {CLAIM_SCHEMAS}")
        if not 1 <= int(self.record_len) <= 64:
            raise ValueError("record_len must be in [1, 64]")
        if int(self.measure_noise) < 0:
            raise ValueError("measure_noise must be >= 0")
        object.__setattr__(self, "mech_split", tuple(
            s if isinstance(s, MechSplit) else MechSplit(**s) for s in self.mech_split))

    @staticmethod
    def all_off(**kw) -> "M4Config":
        """The section 0 reduction configuration: instruments = records = formal_bridge = False."""
        base = dict(instruments=False, records=False, formal_bridge=False)
        base.update(kw)
        return M4Config(**base)

    @classmethod
    def from_dict(cls, d: dict) -> "M4Config":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown M4Config fields: {sorted(unknown)}")
        d = dict(d)
        d["mech_split"] = tuple(MechSplit(**s) for s in d.get("mech_split", ()))
        return cls(**d)


def _profile_dicts(d: dict) -> dict:
    """JSON rule for v4 profile flags: ``instruments`` is omitted when True (v3 JSON and hashes unchanged)."""
    m3 = d.get("m3")
    if m3 is not None:
        for p in m3.get("profiles", ()):
            if p.get("instruments", True) is True:
                p.pop("instruments", None)
    return d


def _profiles_from(m3: dict) -> dict:
    m3 = dict(m3)
    if "profiles" in m3:
        m3["profiles"] = tuple(
            (SensorProfile4 if "instruments" in p else SensorProfile)(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in p.items()}) for p in m3["profiles"])
    return m3


@dataclass(frozen=True)
class WorldConfigV4(WorldConfig):
    """Staging stand-in for WorldConfig with the v4 field (section 0)."""
    m4: M4Config | None = None

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        for k in ("m2", "m3", "m4"):
            if d.get(k) is None:
                d.pop(k, None)
        return json.dumps(_profile_dicts(d), sort_keys=True, separators=(",", ":"))

    @property
    def schema_version(self) -> int:
        return SCHEMA_VERSION_V4 if self.m4 is not None else WorldConfig.schema_version.fget(self)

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
    def from_json(cls, text: str) -> "WorldConfigV4":
        d = json.loads(text)
        m4 = d.pop("m4", None)
        m3 = d.pop("m3", None)
        base = WorldConfig.from_json(json.dumps(d))
        kw = {f.name: getattr(base, f.name) for f in dataclasses.fields(WorldConfig)}
        if m3 is not None:
            m3d = _profiles_from(m3)
            kw["m3"] = M3Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in m3d.items()})
        return cls(**kw, m4=M4Config.from_dict(m4) if m4 is not None else None)


def m4_of(cfg) -> M4Config | None:
    return getattr(cfg, "m4", None)


def check_config(cfg) -> None:
    """Section 0: a v4 world needs m2 (records live on matter) and m3 (dictation uses the v3 speech); records need
    m2.marks (the D6-30 v2-off base is allowed with marks on). formal_bridge is not part of M4 (N10)."""
    m4 = m4_of(cfg)
    if m4 is None:
        return
    if getattr(cfg, "m2", None) is None or getattr(cfg, "m3", None) is None:
        raise ValueError("a v4 world needs m2 and m3 (contract v4 section 0)")
    if m4.records and not cfg.m2.marks:
        raise ValueError("records need m2.marks = True (contract v4 section 0)")
    if m4.formal_bridge:
        raise NotImplementedError("formal_bridge / VERIFY is dropped from M4 (ruling N10)")


# ---------------------------------------------------------------- derived config quantities
def record_len(cfg) -> int:
    return int(m4_of(cfg).record_len)


def speech_bandwidth(cfg) -> int:
    """B_s of the speech FIFO: the v3 bandwidth, or 1 symbol per frame in emit mode."""
    return max(1, schema3.bandwidth(cfg))


def speech_frames(cfg) -> int:
    """Frames held in agent_speech: L_rec // B_s (the last L_rec - B_s * frames positions stay 0)."""
    return record_len(cfg) // speech_bandwidth(cfg)


def n_quantities(cfg) -> int:
    """Q = K + 4 MEASURE quantities (3.4)."""
    return cfg.chemistry.n_species + 4


def profile_instruments(profile) -> bool:
    return bool(getattr(profile, "instruments", True))


# ---------------------------------------------------------------- actions (3.2)
def v3_n_actions(cfg) -> int:
    """d: the v1 / v2 / v3 action count (the v4 ids follow)."""
    return schema3.n_actions(cfg)


def a_measure(cfg, q: int) -> int:
    return v3_n_actions(cfg) + q


def a_inscribe(cfg) -> int:
    return v3_n_actions(cfg) + n_quantities(cfg)


def a_read(cfg) -> int:
    return v3_n_actions(cfg) + n_quantities(cfg) + 1


def a_verify(cfg) -> int:
    return v3_n_actions(cfg) + n_quantities(cfg) + 2


def n_actions(cfg) -> int:
    d = v3_n_actions(cfg)
    return d if m4_of(cfg) is None else d + n_quantities(cfg) + 3


def decode(cfg, a: int) -> tuple[str, int]:
    if m4_of(cfg) is not None:
        d, Q = v3_n_actions(cfg), n_quantities(cfg)
        if d <= a < d + Q:
            return "MEASURE", a - d
        if a == d + Q:
            return "INSCRIBE", 0
        if a == d + Q + 1:
            return "READ", 0
        if a == d + Q + 2:
            return "VERIFY", 0
    if not 0 <= a < n_actions(cfg):
        raise ValueError(f"action id {a} outside [0, {n_actions(cfg)})")
    return schema3.decode(cfg, a)


def action_factors(cfg) -> list[tuple[str, int]]:
    return [decode(cfg, a) for a in range(n_actions(cfg))]


V4_ACTION_TYPES = ("MEASURE", "INSCRIBE", "READ", "VERIFY")
ACTION_TYPES = tuple(schema3.ACTION_TYPES) + V4_ACTION_TYPES


def action_cost(cfg, a: int) -> int:
    m4 = m4_of(cfg)
    kind, _ = decode(cfg, a)
    if m4 is not None and kind in V4_ACTION_TYPES:
        return {"MEASURE": m4.measure_cost, "INSCRIBE": m4.inscribe_cost, "READ": m4.read_cost,
                "VERIFY": m4.verify_step_cost}[kind]
    return schema3.action_cost(cfg, a)


def action_cost_table(cfg) -> list[int]:
    return [action_cost(cfg, a) for a in range(n_actions(cfg))]


# ---------------------------------------------------------------- fields (3.1, 3.9)
def state_fields(cfg) -> list[tuple[str, str, tuple]]:
    out = schema3.state_fields(cfg)
    if m4_of(cfg) is None:
        return out
    A, H, W, L = cfg.n_agents, cfg.height, cfg.width, record_len(cfg)
    return out + [
        ("agent_reading", "int32", (A, 2)),      # last MEASURE: (q + 1, value); (0, 0) if none succeeded last tick
        ("agent_speech", "int32", (A, L)),       # own last L // B_s speech frames, oldest first; silence = 0
        ("agent_read", "int32", (A, L)),         # record read by READ last tick (0 otherwise)
        ("cell_record", "int32", (H, W, L)),     # record symbols 0..S; non-blank only on cells holding matter
    ]


def param_fields(cfg, n_reactions: int, n_sources: int) -> list[tuple[str, str, tuple]]:
    return schema3.param_fields(cfg, n_reactions, n_sources)          # v4 adds no params


HIDDEN_PARAMS_V4 = tuple(schema3.HIDDEN_PARAMS_V3)                    # unchanged (4.4)


def event_fields(cfg, n_reactions: int) -> list[tuple[str, str, tuple]]:
    out = schema3.event_fields(cfg, n_reactions)
    if m4_of(cfg) is None:
        return out
    A = cfg.n_agents
    return out + [("measure_q", "int32", (A,)), ("inscribed", "int32", (A,)), ("read_ok", "int32", (A,)),
                  ("verify_status", "int32", (A,)), ("verify_steps", "int32", (A,))]


# ---------------------------------------------------------------- observation layout names (3.6; observe is EL's)
READING_BITS = 24


def obs_grid_channels(cfg) -> list[str]:
    out = list(schema.obs_grid_channels(cfg))
    return out if m4_of(cfg) is None else out + ["record"]


def obs_vec_fields(cfg) -> list[str]:
    out = list(schema.obs_vec_fields(cfg))
    if m4_of(cfg) is None:
        return out
    d = schema.n_actions(cfg)
    if len([n for n in out if n.startswith("last_action_")]) == d and d < n_actions(cfg):   # staged: extend one-hot
        j = out.index(f"last_action_{d - 1}") + 1
        out[j:j] = [f"last_action_{a}" for a in range(d, n_actions(cfg))]
    Q, L, S = n_quantities(cfg), record_len(cfg), cfg.n_symbols
    return (out + [f"reading_q_{q}" for q in range(Q + 2)] + ["reading_neg"] +
            [f"reading_bit_{b}" for b in range(READING_BITS)] + [f"read_{l}_{s}" for l in range(L) for s in range(S)])


# ---------------------------------------------------------------- once config / schema carry v4 (lead patch applied)
if hasattr(_config, "M4Config"):
    from ..config import SCHEMA_VERSION_V4, M4Config, MechSplit  # noqa: F811
    SensorProfile4 = SensorProfile                                        # noqa: F811
    WorldConfigV4 = WorldConfig                                           # noqa: F811
    check_config = schema.check_v4_config                                 # noqa: F811
    v3_n_actions = schema.v3_n_actions                                    # noqa: F811
    a_measure, a_inscribe, a_read, a_verify = schema.a_measure, schema.a_inscribe, schema.a_read, schema.a_verify  # noqa
    n_actions, decode, action_cost = schema.n_actions, schema.decode_action, schema.action_cost  # noqa: F811
    action_factors, action_cost_table = schema.action_factors, schema.action_cost_table  # noqa: F811
    ACTION_TYPES, V4_ACTION_TYPES = schema.ACTION_TYPES, schema.V4_ACTION_TYPES  # noqa: F811
    state_fields, param_fields, event_fields = schema.state_fields, schema.param_fields, schema.event_fields  # noqa
    obs_grid_channels, obs_vec_fields = schema.obs_grid_channels, schema.obs_vec_fields  # noqa: F811
    HIDDEN_PARAMS_V4 = schema.HIDDEN_PARAMS                               # noqa: F811
    n_quantities, record_len, speech_bandwidth = schema.n_quantities, schema.record_len, schema.speech_bandwidth  # noqa

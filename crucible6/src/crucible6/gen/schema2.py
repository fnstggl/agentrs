"""Contract v2 configuration and schema additions (INTERFACE_CONTRACTS_v2 sections 0, 2, 3.1-3.3, 3.10; rulings
L1-L15), STAGED here by workstream CD.

``config.py`` and ``schema.py`` are lead-owned. Until the lead applies the proposed patch (docs/status/CD.json,
"schema_patch_proposal"), this module is the single place that defines the v2 additions; gen and ref read them only
through the functions below, so switching to the lead's versions is a one-line change per function:

* ``M2Config``: the frozen dataclass of section 2 with the rulings applied (contact_conduction on by default (L1),
  composition-dependent thresholds (L6): ``ex_threshold_base_range`` + ``p_excitability`` / ``excitability_range``).
* ``WorldConfigV2``: WorldConfig plus ``m2: M2Config | None = None`` (JSON omits ``m2`` when None, so v1 worlds keep
  their spec hash; with m2 set the hash prefix is ``crucible6/world/v2/``).
* ``m2_of(cfg)``: the M2Config of a world or None (works for WorldConfig too, once it gets the field).
* v2 state / param / event fields (appended after v1), action ids and costs, ``action_factors`` (L13), hidden params.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

from .. import schema
from ..config import ChemistryBudget, WorldConfig

SCHEMA_VERSION_V2 = 2
EX_FIRE_COST = 1          # L5: every firing radiates 1 energy unit (heat -> ledger_energy_out)


@dataclass(frozen=True)
class M2Config:
    # layer toggles (L12: disabled layers keep their action ids; such actions are charged and fail)
    bonds: bool = True
    push: bool = True
    excitation: bool = True
    ex_chem: bool = True
    marks: bool = True
    contact_conduction: bool = True        # L1: core, on by default
    vm: bool = False                       # L11: optional, reference backend only
    # constants
    bond_max: int = 4
    bond_energy: int = 4
    push_max_cells: int = 8                # L3
    push_force: int = 800
    push_mass_shift: int = 5
    n_marks: int = 4
    spark_energy: int = 4
    act_stim: int = 8
    attach_cost: int = 1
    detach_cost: int = 1
    push_cost: int = 1
    activate_cost: int = 1
    mark_cost: int = 1
    exec_cost: int = 1
    # generator (section 4; L6 adds p_excitability / excitability_range and renames the threshold to a base)
    bond_aff_max: int = 3
    p_bondable: float = 0.5
    p_excitable: float = 0.5
    p_inhibitor: float = 0.34
    p_econd: float = 0.25
    p_ex_sensitive: float = 0.5
    p_excitability: float = 0.5
    excitability_range: tuple = (-1, 1)
    bond_threshold_range: tuple = (2, 6)
    bond_melt_range: tuple = (192, 384)
    ex_min_range: tuple = (2, 6)
    ih_min_range: tuple = (2, 6)
    econd_min_range: tuple = (2, 6)
    ex_threshold_base_range: tuple = (2, 3)
    ex_refractory_range: tuple = (1, 3)
    ex_energy_range: tuple = (1, 4)
    ex_fire_heat_range: tuple = (128, 320)
    # VM (section 7)
    vm_max_len: int = 32
    vm_stack: int = 8
    vm_max_steps: int = 64
    vm_instr_cost: int = 1
    vm_call_depth: int = 2
    vm_bootstrap: str = "genesis"

    @staticmethod
    def all_off(**kw) -> "M2Config":
        """Every layer toggle off (the section 0 reduction configuration)."""
        base = dict(bonds=False, push=False, excitation=False, ex_chem=False, marks=False, contact_conduction=False,
                    vm=False)
        base.update(kw)
        return M2Config(**base)


@dataclass(frozen=True)
class WorldConfigV2(WorldConfig):
    """Staging stand-in for ``WorldConfig`` with the v2 field (section 0)."""
    m2: M2Config | None = None

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        if d.get("m2") is None:
            d.pop("m2", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    def spec_hash(self, seed: int) -> str:
        version = 1 if self.m2 is None else SCHEMA_VERSION_V2
        h = hashlib.sha256()
        h.update(f"crucible6/world/v{version}/".encode())
        h.update(self.to_json().encode())
        h.update(f"/seed={int(seed) & 0xFFFFFFFF}".encode())
        return h.hexdigest()

    @property
    def n_actions(self) -> int:
        return n_actions(self)

    @classmethod
    def from_json(cls, text: str) -> "WorldConfigV2":
        d = json.loads(text)
        m2 = d.pop("m2", None)
        base = WorldConfig.from_json(json.dumps(d))
        if m2 is not None:
            m2 = M2Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in m2.items()})
        return cls(**{f.name: getattr(base, f.name) for f in dataclasses.fields(WorldConfig)}, m2=m2)


def v2_config(m2: M2Config | None = None, chemistry: ChemistryBudget | None = None, **kw) -> WorldConfigV2:
    """A v2 world config (default M2Config unless given)."""
    if chemistry is not None:
        kw["chemistry"] = chemistry
    return WorldConfigV2(m2=m2 if m2 is not None else M2Config(), **kw)


def m2_of(cfg) -> M2Config | None:
    return getattr(cfg, "m2", None)


# ---------------------------------------------------------------- actions (section 3.3, L13)
def v1_n_actions(cfg) -> int:
    return schema.n_actions(cfg)


def a_attach(cfg, rel: int) -> int:
    return v1_n_actions(cfg) + rel


def a_detach(cfg, rel: int) -> int:
    return v1_n_actions(cfg) + 3 + rel


def a_push(cfg) -> int:
    return v1_n_actions(cfg) + 6


def a_activate(cfg) -> int:
    return v1_n_actions(cfg) + 7


def a_mark(cfg, v: int) -> int:
    return v1_n_actions(cfg) + 8 + v


def a_exec(cfg) -> int:
    return v1_n_actions(cfg) + 9 + m2_of(cfg).n_marks


def n_actions(cfg) -> int:
    m2 = m2_of(cfg)
    return v1_n_actions(cfg) if m2 is None else v1_n_actions(cfg) + 10 + m2.n_marks


ACTION_TYPES = ("WAIT", "MOVE", "TURN_L", "TURN_R", "GRASP", "RELEASE", "REACT", "APPLY_HEAT", "EMIT",
                "ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "EXEC")


def decode(cfg, a: int) -> tuple[str, int]:
    """Flat action id -> (type, argument) for v1 and v2 worlds; ValueError outside [0, n_actions)."""
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    b = v1_n_actions(cfg)
    m2 = m2_of(cfg)
    if a == schema.A_WAIT:
        return "WAIT", 0
    if a == schema.A_MOVE:
        return "MOVE", 0
    if a == schema.A_TURN_L:
        return "TURN_L", 0
    if a == schema.A_TURN_R:
        return "TURN_R", 0
    if 4 <= a < 4 + K:
        return "GRASP", a - 4
    if 4 + K <= a < 4 + 2 * K:
        return "RELEASE", a - 4 - K
    if a == schema.a_react(cfg):
        return "REACT", 0
    if a == schema.a_heat(cfg):
        return "APPLY_HEAT", 0
    if schema.a_emit(cfg, 0) <= a < schema.a_emit(cfg, 0) + S:
        return "EMIT", a - schema.a_emit(cfg, 0)
    if m2 is not None:
        if b <= a < b + 3:
            return "ATTACH", a - b
        if b + 3 <= a < b + 6:
            return "DETACH", a - b - 3
        if a == b + 6:
            return "PUSH", 0
        if a == b + 7:
            return "ACTIVATE", 0
        if b + 8 <= a <= b + 8 + m2.n_marks:
            return "MARK", a - b - 8
        if a == b + 9 + m2.n_marks:
            return "EXEC", 0
    raise ValueError(f"action id {a} outside [0, {n_actions(cfg)})")


def action_factors(cfg) -> list[tuple[str, int]]:
    """L13: per flat action id, its (action type, argument)."""
    return [decode(cfg, a) for a in range(n_actions(cfg))]


def action_cost(cfg, a: int) -> int:
    kind, _ = decode(cfg, a)
    m2 = m2_of(cfg)
    if kind in ("ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "EXEC"):
        return {"ATTACH": m2.attach_cost, "DETACH": m2.detach_cost, "PUSH": m2.push_cost,
                "ACTIVATE": m2.activate_cost, "MARK": m2.mark_cost, "EXEC": m2.exec_cost}[kind]
    return schema.action_cost(cfg, a)


def action_cost_table(cfg) -> list[int]:
    return [action_cost(cfg, a) for a in range(n_actions(cfg))]


# ---------------------------------------------------------------- fields (sections 3.1, 3.2, 3.10)
def state_fields(cfg) -> list[tuple[str, str, tuple]]:
    out = schema.state_fields(cfg)
    if m2_of(cfg) is None:
        return out
    H, W = cfg.height, cfg.width
    return out + [
        ("cell_bond", "int32", (H, W, 2)),       # [y,x,0] bond (y,x)-(y,x+1); [y,x,1] bond (y,x)-(y+1,x)
        ("cell_excite", "int32", (H, W)),        # 1 excited, 0 rest, -r..-1 refractory
        ("cell_mark", "int32", (H, W)),          # 0 blank, 1..n_marks
    ]


V2_SPECIES_PARAMS = ("species_bond_aff", "species_excit", "species_inhib", "species_econd", "species_excitability")
V2_SCALAR_PARAMS = ("bond_threshold", "bond_melt_heat", "ex_min", "ih_min", "ex_threshold_base", "ex_refractory",
                    "ex_energy", "ex_fire_heat", "econd_min", "vm_material")


def param_fields(cfg, n_reactions: int, n_sources: int) -> list[tuple[str, str, tuple]]:
    out = schema.param_fields(cfg, n_reactions, n_sources)
    if m2_of(cfg) is None:
        return out
    K = cfg.chemistry.n_species
    return (out + [(name, "int32", (K,)) for name in V2_SPECIES_PARAMS] +
            [("rx_ex_drop", "int32", (n_reactions,))] + [(name, "int32", ()) for name in V2_SCALAR_PARAMS])


HIDDEN_PARAMS_V2 = schema.HIDDEN_PARAMS + V2_SPECIES_PARAMS + ("rx_ex_drop",) + V2_SCALAR_PARAMS


def hidden_params(cfg) -> tuple[str, ...]:
    return schema.HIDDEN_PARAMS if m2_of(cfg) is None else HIDDEN_PARAMS_V2


def event_fields(cfg, n_reactions: int) -> list[tuple[str, str, tuple]]:
    """Fixed-shape events (v1.1 3.2, then v2 3.10 appended)."""
    A, NA, H, W = cfg.n_agents, cfg.chemistry.n_atoms, cfg.height, cfg.width
    out = [("actions", "int32", (A,)), ("ok", "int32", (A,)), ("died", "int32", (A,)),
           ("rx_cell_count", "int32", (n_reactions,)), ("rx_agent_count", "int32", (n_reactions,)),
           ("energy_in", "int64", ()), ("energy_out", "int64", ()), ("atoms_in", "int64", (NA,))]
    if m2_of(cfg) is None:
        return out
    return out + [("act_front", "int32", (A, 2)), ("act_dir", "int32", (A,)), ("origin", "int32", (H, W)),
                  ("ex_fired", "int32", ()), ("bond_units_made", "int32", ()), ("bond_units_broken", "int32", ()),
                  ("push_mass", "int32", (A,)), ("vm_steps", "int32", (A,)), ("vm_status", "int32", (A,))]


VM_STATUS = {"none": 0, "halt": 1, "end": 2, "fuel": 3, "limit": 4, "error": 5}

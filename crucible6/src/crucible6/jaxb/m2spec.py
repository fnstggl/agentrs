"""Contract v2 (INTERFACE_CONTRACTS_v2.md + lead rulings L1-L15) as jaxb reads it: config, action ids, fields.

PROVISIONAL. The code-level v2 contract (`config.M2Config`, schema v2 fields and action ids) belongs to the technical
lead and is not on this branch yet. Until it lands this module carries a transcription of the contract tables so that
jaxb v2 can be written and tested; every name below is the contract's name. When `crucible6.config.M2Config` exists
it is used instead of the stand-in (and `schema` v2 helpers, if present, take precedence).

Rulings applied (v2 section L): L1 contact conduction CORE and on by default, weight 1 per unbonded conducting
neighbour; L2 DETACH refunds bond_energy to the agent (cap, excess heat at the agent's cell); L3 N = 8, no transitive
pushing; L5 every firing moves 1 heat unit to the radiation sink and needs heat >= ex_energy + 1; L6 per-cell firing
threshold max(1, ex_threshold - sum_k species_excitability[k] * min(matter[k], 3)); L11 no EXEC in jaxb (charged and
fails, like a disabled layer, L12); L14 v2 agent REACT picks the most specific applicable reaction; L15 reaction
condition expressions (hook: crucible6.law.eval_jax when available).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .. import config as _config
from .. import schema
from ..config import WorldConfig


@dataclass(frozen=True)
class M2ConfigStandIn:
    """Transcription of INTERFACE_CONTRACTS_v2 section 2 (+ L1: contact_conduction on by default)."""
    bonds: bool = True
    push: bool = True
    excitation: bool = True
    ex_chem: bool = True
    marks: bool = True
    contact_conduction: bool = True        # L1: CORE, on by default
    vm: bool = False                       # L11: reference backend only; EXEC fails in jaxb
    bond_max: int = 4
    bond_energy: int = 4
    push_max_cells: int = 8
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


M2Config = getattr(_config, "M2Config", M2ConfigStandIn)


@dataclass(frozen=True)
class WorldConfigV2StandIn(WorldConfig):
    """WorldConfig + the v2 field `m2` (contract section 0), until config.WorldConfig has it."""
    m2: object = None


def make_cfg(m2=None, **kw) -> WorldConfig:
    """A world config with an m2 section, using the contract's WorldConfig when it already has `m2`."""
    if "m2" in {f.name for f in dataclasses.fields(WorldConfig)}:
        return WorldConfig(m2=m2, **kw)
    if m2 is None:
        return WorldConfig(**kw)                       # a v1 world is a plain v1 config
    return WorldConfigV2StandIn(m2=m2, **kw)


def m2_of(cfg):
    return getattr(cfg, "m2", None)


def is_v2(cfg) -> bool:
    return m2_of(cfg) is not None


# ---------------------------------------------------------------- actions (v2 section 3.3: appended after EMIT)
def v1_n_actions(cfg) -> int:
    return 6 + 2 * cfg.chemistry.n_species + cfg.n_symbols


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
    if not is_v2(cfg):
        return v1_n_actions(cfg)
    return v1_n_actions(cfg) + 10 + m2_of(cfg).n_marks


def action_cost_table(cfg) -> list[int]:
    v1 = [schema.action_cost(cfg, a) for a in range(v1_n_actions(cfg))]
    if not is_v2(cfg):
        return v1
    m = m2_of(cfg)
    return (v1 + [m.attach_cost] * 3 + [m.detach_cost] * 3 + [m.push_cost, m.activate_cost]
            + [m.mark_cost] * (m.n_marks + 1) + [getattr(m, "exec_cost", 1)])


# ---------------------------------------------------------------- fields (v2 sections 3.1, 3.2; appended)
def state_fields(cfg) -> list[tuple[str, str, tuple]]:
    f = schema.state_fields(cfg)
    if not is_v2(cfg):
        return f
    H, W = cfg.height, cfg.width
    return f + [("cell_bond", "int32", (H, W, 2)), ("cell_excite", "int32", (H, W)), ("cell_mark", "int32", (H, W))]


V2_SCALAR_PARAMS = ("bond_threshold", "bond_melt_heat", "ex_min", "ih_min", "ex_threshold", "ex_refractory",
                    "ex_energy", "ex_fire_heat", "econd_min", "vm_material")
V2_SPECIES_PARAMS = ("species_bond_aff", "species_excit", "species_inhib", "species_econd",
                     "species_excitability")            # last one: ruling L6
V2_RX_PARAMS = ("rx_ex_drop",)


def param_fields(cfg, n_reactions: int, n_sources: int) -> list[tuple[str, str, tuple]]:
    f = schema.param_fields(cfg, n_reactions, n_sources)
    if not is_v2(cfg):
        return f
    K = cfg.chemistry.n_species
    return (f + [(n, "int32", (K,)) for n in V2_SPECIES_PARAMS] + [("rx_ex_drop", "int32", (n_reactions,))]
            + [(n, "int32", ()) for n in V2_SCALAR_PARAMS])

"""M3 world families (INTERFACE_CONTRACTS_v3 section 5) as GENERATOR CONFIGURATIONS: each family is a WorldConfigV3
(profiles, placement, budgets) from which ``gen.generate`` / ``gen.generate_admitted`` draw worlds per seed. No
family contains a script, a task or a meaning; asymmetry comes from bodies (sensor profiles), geography (placement,
sparse resources, boulders) and per-world laws (which species is fuel, which are gated).

    cfg = family_config("F1_scout_forager")
    params, state0, report, seed_used = gen.generate_admitted(cfg, seed)
"""
from __future__ import annotations

import dataclasses

from ..config import ChemistryBudget, M2Config
from .schema3 import M3Config, SensorProfile, WorldConfigV3

FAMILIES = ("F1_scout_forager", "F2_assay_novice", "F3_joint_production", "F4_complementary")


def family_config(name: str, n_symbols: int = 4, **overrides) -> WorldConfigV3:
    """The world configuration of an M3 family (section 5); ``overrides`` replace WorldConfig fields."""
    if name == "F1_scout_forager":
        # private location: a far-sighted scout that sees species, a short-sighted forager; sparse resources;
        # the two bodies start in disjoint halves
        m3 = M3Config(bandwidth=2, comm_range=-1, placement="split", push_pool=False,
                      profiles=(SensorProfile(radius=7, compass=True), SensorProfile(radius=1, compass=True)),
                      agent_profile=(0, 1))
        base = dict(height=24, width=24, n_agents=2, view=15, deposit_fraction=0.03, n_sources=2, m3=m3)
    elif name == "F2_assay_novice":
        # private law knowledge: an assay body and a plain body; candidate-rich chemistry (8 species), the fuel
        # species differs per world; n_symbols covers the species so a species can be named
        m3 = M3Config(bandwidth=1, comm_range=-1, push_pool=False,
                      profiles=(SensorProfile(radius=5, compass=True, assay=True), SensorProfile(radius=3, compass=True)),
                      agent_profile=(0, 1))
        base = dict(height=16, width=16, n_agents=2, view=11, chemistry=ChemistryBudget(n_species=8, n_reactions=8),
                    m3=m3)
        n_symbols = max(n_symbols, 8)
    elif name == "F3_joint_production":
        # joint production: loose heavy matter (boulders) that only pooled force moves, high activation ranges
        # (two heaters), v2 excitation-gated chemistry; marks share the speech alphabet (M8)
        m3 = M3Config(bandwidth=2, comm_range=5, boulder_fraction=0.04, push_pool=True)
        base = dict(height=20, width=20, n_agents=4, chemistry=ChemistryBudget(activation_max=160),
                    m2=M2Config(n_marks=n_symbols), m3=m3)
    elif name == "F4_complementary":
        # complementary bodies: each body perceives a small drawn subset of the species (low frac, drawn per world
        # and per profile); a reaction needing reactants outside one body's subset needs the other body
        m3 = M3Config(bandwidth=2, comm_range=4, push_pool=False, profile_species_frac=0.34,
                      profiles=(SensorProfile(species_visible="draw", compass=True),
                                SensorProfile(species_visible="draw", compass=True)),
                      agent_profile=(0, 1))
        base = dict(height=16, width=16, n_agents=2, m3=m3)
    else:
        raise ValueError(f"unknown family {name!r}; known: {FAMILIES}")
    base["n_symbols"] = n_symbols
    base.update(overrides)
    return WorldConfigV3(**base)


def with_m3(cfg: WorldConfigV3, **m3_overrides) -> WorldConfigV3:
    return dataclasses.replace(cfg, m3=dataclasses.replace(cfg.m3, **m3_overrides))

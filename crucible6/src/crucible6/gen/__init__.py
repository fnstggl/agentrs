"""World generator (INTERFACE_CONTRACTS section 2): chemistry, terrain, sources, sunlight, admission.

    params = gen.generate(cfg, seed)
    state0 = gen.initial_state(cfg, params, seed)
    report = gen.admit(cfg, params, state0)
    params, state0, report, seed_used = gen.generate_admitted(cfg, seed, max_tries=64)
    learner_side = gen.public_params(params)
"""
from __future__ import annotations

from .admission import admit, generate_admitted, obtainable_species, seed_walk
from .world import generate, generation_info, initial_state, public_params

__all__ = ["generate", "initial_state", "admit", "generate_admitted", "public_params", "generation_info",
           "obtainable_species", "seed_walk"]

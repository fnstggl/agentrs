"""L2 family variants and shuffled-mechanism support (INTERFACE_CONTRACTS_v4 7.1, 7.2; D6-72), workstream CD.

    cfg = gen.l2.family_config_l2("M4-thermal-L2")
    params, state0, report, seed_used = gen.l2.generate_admitted_l2(cfg, seed)
    G = gen.l2.gated_reactions(cfg, params, state0)            # evaluator-side: the I metric's reactions
    pool, records = gen.l2.build_pool(cfg, seeds)              # training / sealed pools (+ shuffle programs)
    shuf = gen.l2.shuffled_pool(pool, records["targets"], records["programs"])

Design record: docs/status/CD_L2_family.md. The L2 code lives in this subpackage, not in gen/*.py, so that
``env.pool.generator_source_hash`` (gen/*.py and ref/*.py, which sealed L1 / L4 pools verify against) is unchanged
by its addition. L2 pools record ``l2_source_hash()`` of this package next to the generator source hash.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .family import (L2_FAMILIES, L2_OVERRIDES, SHUFFLE_K, SPLITS, UnvalidatedFamily, admit_l2, chemistry,
                     cone_positive, config_summary, family_config_l2, free_species, gated_reactions,
                     generate_admitted_l2, held_out_region, l2_property, near_cells, program_dependent, shuffle_rule)
from .shuffle import shuffle_candidates, shuffled_pool, variants
from .pools import build_pool, dev_seeds_l2

_DIR = Path(__file__).resolve().parent


def l2_source_hash() -> str:
    """sha256 over this package's source files (name + bytes, sorted), recorded in L2 pool manifests."""
    h = hashlib.sha256()
    for f in sorted(_DIR.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


__all__ = ["L2_FAMILIES", "L2_OVERRIDES", "SHUFFLE_K", "SPLITS", "UnvalidatedFamily", "held_out_region",
           "shuffle_rule", "admit_l2", "chemistry", "cone_positive", "config_summary",
           "family_config_l2", "free_species", "gated_reactions", "generate_admitted_l2", "l2_property",
           "near_cells", "program_dependent", "shuffle_candidates", "shuffled_pool", "variants", "build_pool",
           "dev_seeds_l2", "l2_source_hash"]

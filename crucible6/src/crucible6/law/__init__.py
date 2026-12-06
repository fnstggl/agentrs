"""Typed, bounded law-expression language for generated local mechanisms (MASTER_SPEC Part 6; contract v2 ruling
L15; amendment docs/INTERFACE_CONTRACTS_v2_1_LAW.md).

    bc = law.generate(cfg, seed, n_reactions)          # int32[R, L] postfix bytecode, one condition per reaction
    f = law.cell_fields(np, heat, excite, deg, matter_planes)   # int32[F, H, W], F = 2 (3 + K)
    law.eval_np(bc, f)                                  # reference: typed tree evaluation, int32[R, H, W]
    law.eval_jax(bc, f)                                 # fixed-length scan stack machine (jit / vmap)
    law.fingerprint(bc, K, level, rx); law.network_fingerprint(bc, K, rx)
    law.pretty(bc[r], K)                                # evaluator-side reports only, never shown to learners

Import order: this package depends only on ``crucible6.rng`` (and numpy; jax lazily inside ``eval_jax``), so
``config``, ``gen``, ``ref`` and ``jaxb`` may all import it.
"""
from __future__ import annotations

from .budget import LawBudget, budget_of, conditions_enabled
from .evaluate import bond_degree, cell_fields, eval_np, eval_np_machine, neighbour_sum
from .structure import LEVELS, canonical, fingerprint, network_fingerprint, reads, roles_of
from .generator import empty, generate, generate_with_info, probe_bank
from .lang import (InvalidProgram, decode, encode, machine_slots, n_fields, pretty, stack_bound, stack_depth,
                   validate)


def eval_jax(bytecode, fields, stack_max: int = 8):
    """Batched evaluation (see ``crucible6.law.jax_eval.eval_jax``)."""
    from .jax_eval import eval_jax as _f
    return _f(bytecode, fields, stack_max)


__all__ = ["LawBudget", "budget_of", "conditions_enabled", "generate", "generate_with_info", "empty", "probe_bank",
           "eval_np", "eval_np_machine", "eval_jax", "cell_fields", "bond_degree", "neighbour_sum", "machine_slots",
           "fingerprint", "network_fingerprint", "canonical", "roles_of", "reads", "LEVELS", "decode", "encode",
           "validate", "pretty", "n_fields", "stack_bound", "stack_depth", "InvalidProgram"]

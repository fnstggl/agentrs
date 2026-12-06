"""Artificial chemistry: atoms -> species -> every atom-conserving reaction (INTERFACE_CONTRACTS section 2).

There is no list of reaction kinds. Species are drawn atom compositions; the candidate reaction set is whatever
rewrites conserve atoms exactly within the size bounds, enumerated deterministically; the world's reactions are a
random subset of it. A bigger ChemistryBudget (more atom types, larger compositions, more species) gives a larger
and structurally richer candidate set with no new code.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from .. import rng
from ..config import WorldConfig
from .draws import (PHASE_ATOMS, PHASE_REACTIONS, PHASE_SPECIES, PHASE_SPECIES_PROPS, Draws)

ATOM_MASS_MAX = 10          # atom masses in [1, 10] (contract section 2)
SPECIES_COND_MAX = 4        # species_cond in [0, 4]
MOBILITY_TABLE = (0, 0, 1, 2)
SIDE_MAX = 2                # reactant / product multisets have total size <= 2 (contract: "<= 2 + 2")


def all_compositions(n_atoms: int, max_size: int) -> list[tuple[int, ...]]:
    """Every nonzero composition vector with total size in [1, max_size], ordered by (size, lexicographic)."""
    out = []
    for size in range(1, max_size + 1):
        for combo in combinations_with_replacement(range(n_atoms), size):
            v = [0] * n_atoms
            for a in combo:
                v[a] += 1
            out.append(tuple(v))
    return out


def draw_atoms(cfg: WorldConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hidden atom base energies in [1, atom_energy_max] and masses in [1, 10]."""
    ch = cfg.chemistry
    d = Draws(seed, rng.STREAM_GEN, PHASE_ATOMS)
    atom_e = np.array([d.between(1, ch.atom_energy_max) for _ in range(ch.n_atoms)], dtype=np.int64)
    atom_m = np.array([d.between(1, ATOM_MASS_MAX) for _ in range(ch.n_atoms)], dtype=np.int64)
    return atom_e, atom_m


def draw_compositions(cfg: WorldConfig, seed: int) -> np.ndarray:
    """n_species distinct nonzero compositions. Each species: size uniform in [1, max_atoms_per_species], then each
    atom slot uniform over atom types; a duplicate is redrawn (bounded), after which the remaining species are the
    first unused compositions in canonical order (only reachable when the budget nearly exhausts the composition
    space). Raises if the budget admits fewer than n_species distinct compositions."""
    ch = cfg.chemistry
    universe = all_compositions(ch.n_atoms, ch.max_atoms_per_species)
    if len(universe) < ch.n_species:
        raise ValueError(f"budget admits only {len(universe)} distinct compositions < n_species={ch.n_species}")
    d = Draws(seed, rng.STREAM_GEN, PHASE_SPECIES)
    chosen: list[tuple[int, ...]] = []
    seen = set()
    attempts = 0
    while len(chosen) < ch.n_species and attempts < 64 * ch.n_species:
        attempts += 1
        size = d.between(1, ch.max_atoms_per_species)
        v = [0] * ch.n_atoms
        for _ in range(size):
            v[d.below(ch.n_atoms)] += 1
        t = tuple(v)
        if t not in seen:
            seen.add(t)
            chosen.append(t)
    for t in universe:
        if len(chosen) >= ch.n_species:
            break
        if t not in seen:
            seen.add(t)
            chosen.append(t)
    return np.array(chosen, dtype=np.int32).reshape(ch.n_species, ch.n_atoms)


def species_properties(cfg: WorldConfig, seed: int, comp: np.ndarray, atom_e: np.ndarray, atom_m: np.ndarray):
    """mu (shifted so every mu >= 1), mass, conductance, mobility."""
    ch = cfg.chemistry
    K = ch.n_species
    d = Draws(seed, rng.STREAM_GEN, PHASE_SPECIES_PROPS)
    bond = np.array([d.between(-ch.bond_energy_max, ch.bond_energy_max) for _ in range(K)], dtype=np.int64)
    cond = np.array([d.between(0, SPECIES_COND_MAX) for _ in range(K)], dtype=np.int64)
    mobility = np.array([MOBILITY_TABLE[d.below(len(MOBILITY_TABLE))] for _ in range(K)], dtype=np.int64)
    mu = comp.astype(np.int64) @ atom_e + bond
    shift = max(0, 1 - int(mu.min()))
    mu = mu + shift
    mass = comp.astype(np.int64) @ atom_m
    return mu.astype(np.int32), mass.astype(np.int32), cond.astype(np.int32), mobility.astype(np.int32)


def side_multisets(n_species: int, max_coeff: int) -> list[tuple[int, ...]]:
    """Every species multiset of total size 1..SIDE_MAX with each coefficient <= max_coeff, as sorted species
    tuples, ordered by (size, lexicographic)."""
    out = []
    for size in range(1, SIDE_MAX + 1):
        for combo in combinations_with_replacement(range(n_species), size):
            if max(combo.count(k) for k in set(combo)) <= max_coeff:
                out.append(combo)
    return out


def enumerate_candidates(comp: np.ndarray, max_coeff: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """All ordered (reactants, products) multiset pairs with equal atom totals and reactants != products, in
    deterministic order (by reactant multiset index, then product multiset index)."""
    K = comp.shape[0]
    sides = side_multisets(K, max_coeff)
    atoms = [tuple(int(x) for x in comp[list(s)].sum(axis=0)) for s in sides]
    by_atoms: dict[tuple[int, ...], list[int]] = {}
    for i, a in enumerate(atoms):
        by_atoms.setdefault(a, []).append(i)
    cands = []
    for i, a in enumerate(atoms):
        for j in by_atoms[a]:
            if j != i:
                cands.append((sides[i], sides[j]))
    return cands


def to_counts(multiset: tuple[int, ...], K: int) -> np.ndarray:
    v = np.zeros(K, dtype=np.int32)
    for k in multiset:
        v[k] += 1
    return v


def draw_reactions(cfg: WorldConfig, seed: int, comp: np.ndarray, mu: np.ndarray):
    """Draw n_reactions candidates without replacement (fewer if the candidate set is smaller), then activation and
    catalyst per drawn reaction. Returns (rx dict, n_candidates)."""
    ch = cfg.chemistry
    K = ch.n_species
    cands = enumerate_candidates(comp, ch.max_coeff)
    d = Draws(seed, rng.STREAM_GEN, PHASE_REACTIONS)
    picks = d.sample(len(cands), ch.n_reactions)
    R = len(picks)
    reactants = np.zeros((R, K), dtype=np.int32)
    products = np.zeros((R, K), dtype=np.int32)
    activation = np.zeros(R, dtype=np.int32)
    catalyst = np.full(R, -1, dtype=np.int32)
    for r, ci in enumerate(picks):
        rs, ps = cands[ci]
        reactants[r] = to_counts(rs, K)
        products[r] = to_counts(ps, K)
    for r in range(R):
        activation[r] = d.between(0, ch.activation_max)
        catalysed = d.chance(ch.p_catalysed)
        choice = d.u32()
        if catalysed:
            eligible = [k for k in range(K) if reactants[r, k] == 0 and products[r, k] == 0]
            if eligible:
                catalyst[r] = eligible[choice % len(eligible)]
    mu64 = mu.astype(np.int64)
    delta_e = reactants.astype(np.int64) @ mu64 - products.astype(np.int64) @ mu64
    rx = {
        "rx_reactants": reactants,
        "rx_products": products,
        "rx_activation": activation,
        "rx_catalyst": catalyst,
        "rx_delta_e": delta_e.astype(np.int32),
    }
    return rx, len(cands)


def generate_chemistry(cfg: WorldConfig, seed: int) -> dict:
    """The chemistry part of the params (species_* and rx_* fields) plus generator-side facts: hidden atom
    properties ``atom_e``/``atom_m`` and the candidate-set size ``n_candidates``."""
    seed = int(seed) & 0xFFFFFFFF
    atom_e, atom_m = draw_atoms(cfg, seed)
    comp = draw_compositions(cfg, seed)
    mu, mass, cond, mobility = species_properties(cfg, seed, comp, atom_e, atom_m)
    rx, n_candidates = draw_reactions(cfg, seed, comp, mu)
    return {"species_comp": comp, "species_mu": mu, "species_mass": mass, "species_cond": cond,
            "species_mobility": mobility, **rx, "atom_e": atom_e, "atom_m": atom_m, "n_candidates": n_candidates}

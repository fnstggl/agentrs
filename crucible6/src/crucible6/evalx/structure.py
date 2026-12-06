"""Structural fingerprints of hidden laws for acceptance E6 (out-of-distribution law structures).

Primary fingerprint: the **reaction rewrite class**. A reaction is a rewrite of molecules into molecules; each
molecule is a multiset of atoms. Its class is that rewrite with atom types renamed canonically (minimum over every
permutation of the atom types taking part) and molecules sorted within each side, plus whether it needs a catalyst:

    "A + BC -> AB + C"          (single displacement)        "AAB -> A + AB"   (decomposition)
    "AB + CD -> AD + BC [cat]"  (catalysed double displacement)

What it keeps (structure): arity and stoichiometry, which atoms are rearranged into which molecules, molecule sizes,
how many distinct atom types interact, catalysis. What it discards (coefficient level): every energy (atom base
energies, bond energies, chemical potentials, delta_e), activation thresholds, masses, conductances, mobilities,
species/atom index labels. Two worlds with the same classes have the same kinds of transformations with possibly
different numbers; a class absent from a reference set is a kind of transformation that set never contains.

Law form (``law_form``): the species-level coefficient pattern of a reaction plus catalysis (the "rewrite shape" of
docs/reviews/M1_REVIEW.md R-E6-1). Agents observe species, never atoms, so the law form is the structure an agent
can see and must model; the rewrite class refines it with the hidden atomic rearrangement. Under contract v1 every
budget expresses at most the same 14 law forms (``law_form_universe``): the rule schema is fixed.

World fingerprint: the set of the world's reaction classes. Secondary fingerprints (reported, not gating):
``gen.fingerprint.reaction_motif`` (molecule sizes only, coarser) and ``gen.fingerprint.topology_hash`` (WL hash of
the species/reaction graph; so fine that almost every world is unique, which is why it is not the primary one).

``support_classes(budget)`` enumerates every class the generator can produce under a ChemistryBudget (all atom
conserving rewrites between molecules of the budget, sides of <= 2 units, coefficients <= max_coeff, either
catalysis flag), so "outside the training support" is decided exactly, independent of sample size.
"""
from __future__ import annotations

from itertools import combinations_with_replacement, permutations

import numpy as np

from ..config import ChemistryBudget
from ..gen.chemistry import SIDE_MAX, all_compositions

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _canon(rows_r: list[tuple[int, ...]], rows_p: list[tuple[int, ...]]) -> tuple:
    """Canonical (reactant molecules, product molecules) under atom-type permutations; rows are atom-count vectors."""
    M = np.array(rows_r + rows_p, dtype=np.int64)
    used = np.flatnonzero(M.sum(axis=0) > 0)
    M = M[:, used]
    nr = len(rows_r)
    best = None
    for perm in permutations(range(M.shape[1])):
        Mp = M[:, list(perm)]
        r = tuple(sorted((tuple(int(v) for v in row) for row in Mp[:nr]), reverse=True))
        p = tuple(sorted((tuple(int(v) for v in row) for row in Mp[nr:]), reverse=True))
        key = (r, p)
        if best is None or key < best:
            best = key
    return best


def reaction_class(comp: np.ndarray, reactants: np.ndarray, products: np.ndarray, catalysed: bool) -> tuple:
    """Canonical rewrite class of one reaction: ((reactant molecules, product molecules), catalysed)."""
    comp = np.asarray(comp)
    rows_r = [tuple(int(v) for v in comp[k]) for k in np.flatnonzero(reactants) for _ in range(int(reactants[k]))]
    rows_p = [tuple(int(v) for v in comp[k]) for k in np.flatnonzero(products) for _ in range(int(products[k]))]
    return (_canon(rows_r, rows_p), bool(catalysed))


def render(cls: tuple) -> str:
    """Human-readable class, e.g. 'A + BC -> AB + C [cat]'."""
    (r, p), cat = cls

    def mol(row):
        return "".join(_LETTERS[a] * n for a, n in enumerate(row)) or "0"
    s = " + ".join(mol(m) for m in r) + " -> " + " + ".join(mol(m) for m in p)
    return s + (" [cat]" if cat else "")


def world_classes(params: dict) -> list[tuple]:
    """Reaction classes of a params-like dict, one per reaction (index order)."""
    comp = params["species_comp"]
    return [reaction_class(comp, params["rx_reactants"][r], params["rx_products"][r],
                           int(params["rx_catalyst"][r]) != -1) for r in range(params["rx_reactants"].shape[0])]


def molecule_size_max(cls: tuple) -> int:
    (r, p), _ = cls
    return max(sum(m) for m in r + p)


def atom_types_involved(cls: tuple) -> int:
    (r, p), _ = cls
    return len(r[0]) if r else 0


# ---------------------------------------------------------------------------- law forms (species level)
def law_form(reactants: np.ndarray, products: np.ndarray, catalysed: bool) -> tuple:
    """The reaction's LAW FORM at the species level (what an agent can observe: species, never atoms): the sorted
    stoichiometric coefficient pattern of each side and whether a catalyst is required, e.g. ((1, 1), (1,), 0) for
    X + Y -> Z. Identical to the "rewrite shape" of docs/reviews/M1_REVIEW.md R-E6-1."""
    return (tuple(sorted(int(x) for x in np.asarray(reactants)[np.asarray(reactants) > 0])),
            tuple(sorted(int(x) for x in np.asarray(products)[np.asarray(products) > 0])), int(bool(catalysed)))


def world_law_forms(params: dict) -> list[tuple]:
    return [law_form(params["rx_reactants"][r], params["rx_products"][r], int(params["rx_catalyst"][r]) != -1)
            for r in range(params["rx_reactants"].shape[0])]


def render_form(form: tuple) -> str:
    """e.g. 'X + Y -> Z [cat]', '2X -> Y'."""
    letters = iter("XYZWVU")

    def side(coeffs):
        return " + ".join((f"{c}" if c > 1 else "") + next(letters) for c in coeffs)
    r, p, cat = form
    return side(r) + " -> " + side(p) + (" [cat]" if cat else "")


def class_law_form(cls: tuple) -> tuple:
    """Law form of an atom-level rewrite class (identical molecules on one side = one species with coefficient)."""
    (r, p), cat = cls

    def pattern(mols):
        counts = {}
        for m in mols:
            counts[m] = counts.get(m, 0) + 1
        return tuple(sorted(counts.values()))
    return (pattern(r), pattern(p), int(cat))


def law_form_universe() -> set:
    """Every coefficient pattern the v1 rule schema can express (each side <= SIDE_MAX = 2 units, catalysed or not):
    3 x 3 x 2 = 18 forms, for ANY ChemistryBudget. 1 -> 1 and 2X -> 2Y can never conserve atoms between distinct
    compositions, so at most 14 occur."""
    sides = [(1,), (2,), (1, 1)]
    return {(a, b, c) for a in sides for b in sides for c in (0, 1)}


def support_classes(budget: ChemistryBudget) -> set:
    """Every reaction class the generator can produce under ``budget`` (exhaustive enumeration; see module doc).

    The generator draws n_species distinct compositions (any composition of the budget can occur) and reactions are
    atom-conserving ordered pairs of distinct species multisets with <= SIDE_MAX units per side and coefficients
    <= max_coeff; a reaction involves <= 2 * SIDE_MAX species, so for n_species >= 2 * SIDE_MAX + 1 every such
    rewrite over budget compositions is realisable with a catalyst available. Raises if that bound does not hold."""
    if budget.n_species < 2 * SIDE_MAX + 1:
        raise ValueError("support enumeration assumes n_species >= 5 (every class realisable, catalyst available)")
    comps = all_compositions(budget.n_atoms, budget.max_atoms_per_species)
    sides = []
    for size in range(1, SIDE_MAX + 1):
        for combo in combinations_with_replacement(range(len(comps)), size):
            if max(combo.count(k) for k in set(combo)) <= budget.max_coeff:
                sides.append(combo)
    by_atoms: dict = {}
    for s in sides:
        atoms = tuple(int(v) for v in np.sum([comps[k] for k in s], axis=0))
        by_atoms.setdefault(atoms, []).append(s)
    out = set()
    for group in by_atoms.values():
        for a in group:
            for b in group:
                if a == b:
                    continue
                key = _canon([comps[k] for k in a], [comps[k] for k in b])
                if budget.p_catalysed < 1:
                    out.add((key, False))
                if budget.p_catalysed > 0:
                    out.add((key, True))
    return out


__all__ = ["reaction_class", "world_classes", "render", "support_classes", "molecule_size_max",
           "atom_types_involved", "law_form", "world_law_forms", "render_form", "class_law_form", "law_form_universe"]

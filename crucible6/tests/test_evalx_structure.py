"""E6 fingerprint: reaction rewrite classes are structural (invariant to relabelling and to every coefficient) and
the enumerated default support contains everything the default generator produces."""
import dataclasses

import numpy as np

from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.evalx import structure as S
from crucible6.evalx.worlds import OOD_BUDGET
from crucible6.gen.chemistry import generate_chemistry


def _rx(comp, reac, prod, cat=False):
    return S.reaction_class(np.array(comp), np.array(reac), np.array(prod), cat)


def test_class_examples_and_rendering():
    comp = [[1, 0], [0, 1], [1, 1]]                       # A, B, AB
    assert S.render(_rx(comp, [1, 1, 0], [0, 0, 1])) == "A + B -> AB"
    assert S.render(_rx(comp, [0, 0, 1], [1, 1, 0], True)) == "AB -> A + B [cat]"
    comp = [[2, 0], [1, 0]]                               # A2, A
    assert S.render(_rx(comp, [0, 2], [1, 0])) == "A + A -> AA"


def test_invariant_to_atom_and_species_relabelling():
    comp = np.array([[1, 0, 0], [0, 2, 0], [1, 1, 1], [0, 1, 1]])
    reac, prod = np.array([1, 0, 0, 1]), np.array([0, 0, 1, 0])
    c0 = S.reaction_class(comp, reac, prod, False)
    for perm_atoms in ([2, 0, 1], [1, 2, 0], [0, 2, 1]):
        for perm_sp in ([3, 2, 1, 0], [1, 0, 3, 2]):
            c2 = comp[:, perm_atoms][perm_sp]
            r2 = np.zeros(4, int)
            p2 = np.zeros(4, int)
            for new, old in enumerate(perm_sp):
                r2[new], p2[new] = reac[old], prod[old]
            assert S.reaction_class(c2, r2, p2, False) == c0
    assert S.reaction_class(comp, prod, reac, False) != c0          # direction is structure
    assert S.reaction_class(comp, reac, prod, True) != c0           # catalysis is structure


def test_independent_of_coefficients():
    """Two worlds that differ only in energies/activations/masses have identical class lists."""
    p = generate_chemistry(WorldConfig(), 123)
    q = dict(p)
    q["species_mu"] = p["species_mu"] * 7 + 3
    q["rx_activation"] = p["rx_activation"][::-1].copy()
    q["rx_delta_e"] = -p["rx_delta_e"]
    q["species_mass"] = p["species_mass"] + 1
    assert S.world_classes(p) == S.world_classes(q)


def test_default_support_contains_generated_classes_and_ood_exceeds_it():
    sup = S.support_classes(ChemistryBudget())
    seen = set()
    for s in range(300):
        seen |= set(S.world_classes(generate_chemistry(WorldConfig(), 10_000 + s)))
    assert seen <= sup and len(seen) > 0.6 * len(sup)
    ood_cfg = WorldConfig(chemistry=OOD_BUDGET)
    outside = sum(any(c not in sup for c in S.world_classes(generate_chemistry(ood_cfg, 20_000 + s)))
                  for s in range(60))
    assert outside > 20
    # every class of a budget with bigger molecules but the same atoms/species counts is still enumerable
    small = dataclasses.replace(ChemistryBudget(), n_atoms=2, max_atoms_per_species=2, n_species=5)
    sup_small = S.support_classes(small)
    assert sup_small <= sup and all(S.molecule_size_max(c) <= 2 for c in sup_small)


def test_law_forms_are_the_same_fixed_schema_for_every_budget():
    """Review R-E6-1: under contract v1 every budget expresses the same 14 law forms; the 4 other patterns of the
    18-form universe are impossible (they need two distinct species with equal composition)."""
    sup = S.support_classes(ChemistryBudget())
    forms = {S.class_law_form(c) for c in sup}
    assert len(forms) == 14 and forms <= S.law_form_universe() and len(S.law_form_universe()) == 18
    for f in S.law_form_universe() - forms:
        assert f[0] == f[1] and f[0] in ((1,), (2,))
    ood_cfg = WorldConfig(chemistry=OOD_BUDGET)
    for s in range(80):
        c = generate_chemistry(ood_cfg, 30_000 + s)
        assert set(S.world_law_forms(c)) <= forms
        assert [S.class_law_form(k) for k in S.world_classes(c)] == S.world_law_forms(c)
    assert S.render_form(((1, 1), (2,), 1)) == "X + Y -> 2Z [cat]"

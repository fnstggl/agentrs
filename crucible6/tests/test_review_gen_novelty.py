"""Independent review (workstream R, M1): is E6 "structural novelty" real or a fingerprint artefact?

Findings of docs/reviews/M1_REVIEW.md (R-E6-1):
* The fingerprints used by test_gen_structure / gen.report call a large share of FRESH SEEDS OF THE SAME BUDGET
  "unseen" (no in-distribution control), and the OOD budget differs in species count and composition sizes, which
  enter the fingerprints directly, so "unseen" is guaranteed by construction.
* At the level of mechanisms, every budget draws from the same finite vocabulary of rewrite shapes (<= 2 units ->
  <= 2 units, coefficient patterns, catalysed or not); the OOD budget adds no new shape.
"""
from __future__ import annotations

import dataclasses

import pytest

from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.gen import fingerprint as fp
from crucible6.gen.chemistry import generate_chemistry

OOD = WorldConfig(chemistry=dataclasses.replace(ChemistryBudget(), n_atoms=5, max_atoms_per_species=5,
                                                n_species=10))


def chems(cfg, n, off):
    return [generate_chemistry(cfg, off + s) for s in range(n)]


def shape(c, r):
    reac, prod = c["rx_reactants"][r], c["rx_products"][r]
    return (tuple(sorted(int(x) for x in reac[reac > 0])), tuple(sorted(int(x) for x in prod[prod > 0])),
            int(c["rx_catalyst"][r] != -1))


@pytest.fixture(scope="module")
def worlds():
    return chems(WorldConfig(), 300, 0), chems(WorldConfig(), 100, 10 ** 6), chems(OOD, 100, 2 * 10 ** 6)


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-E6-1: the E6 fingerprint has no in-distribution control; fresh "
                                       "seeds of the SAME budget are called 'unseen' at a high rate")
def test_e6_fingerprint_rarely_calls_in_distribution_worlds_novel(worlds):
    default, same_budget, _ = worlds
    seen = {fp.simple_fingerprint(c) for c in default}
    rate = sum(fp.simple_fingerprint(c) not in seen for c in same_budget) / len(same_budget)
    assert rate < 0.05, rate


def test_ood_budget_adds_no_new_rewrite_shape(worlds):
    default, _, ood = worlds
    d = {shape(c, r) for c in default for r in range(c["rx_reactants"].shape[0])}
    o = {shape(c, r) for c in ood for r in range(c["rx_reactants"].shape[0])}
    assert o <= d and len(d) <= 18, (sorted(o - d), len(d))

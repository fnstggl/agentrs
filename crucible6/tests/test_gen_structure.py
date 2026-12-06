"""Structural variety of generated chemistries and out-of-distribution structure generation (acceptance E6).

Reaction networks come from atom compositions, not a template list, so (1) topologies vary across seeds, (2) the
variety grows with the ChemistryBudget, and (3) an out-of-distribution budget produces structures that never occur
under the default budget.
"""
import dataclasses

from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.gen import fingerprint as fp
from crucible6.gen.chemistry import enumerate_candidates, generate_chemistry


def budget(**kw):
    return WorldConfig(chemistry=dataclasses.replace(ChemistryBudget(), **kw))


def chems(cfg, n, offset=0):
    return [generate_chemistry(cfg, offset + s) for s in range(n)]


def motifs(cs):
    return {fp.reaction_motif(c, r) for c in cs for r in range(c["rx_reactants"].shape[0])}


def test_topologies_vary_and_grow_with_budget():
    ladder = [("K4", budget(n_species=4)), ("default", WorldConfig()), ("K8", budget(n_species=8)),
              ("K10_R12", budget(n_species=10, n_reactions=12))]
    counts = {}
    for name, cfg in ladder:
        cs = chems(cfg, 200)
        counts[name] = (len({fp.topology_hash(c) for c in cs}),
                        sorted(c["n_candidates"] for c in cs)[100])
    print("distinct WL topologies / median candidate-set size over 200 seeds:", counts)
    topo = [counts[n][0] for n, _ in ladder]
    cand = [counts[n][1] for n, _ in ladder]
    assert counts["default"][0] >= 120                       # default budget: varied networks across seeds
    assert topo[0] < topo[1] < topo[2] <= topo[3]            # variety grows with the budget (200 caps it)
    assert cand == sorted(cand) and cand[-1] > cand[1]       # so does the candidate reaction set


def test_motif_vocabulary_grows_with_composition_budget():
    sizes = {}
    for name, cfg in [("default", WorldConfig()),
                      ("NA4_M4_K10", budget(n_atoms=4, max_atoms_per_species=4, n_species=10, n_reactions=12)),
                      ("NA5_M5_K10", budget(n_atoms=5, max_atoms_per_species=5, n_species=10, n_reactions=12))]:
        sizes[name] = len(motifs(chems(cfg, 200)))
    print("distinct reaction motifs over 200 seeds:", sizes)
    assert sizes["default"] < sizes["NA4_M4_K10"] < sizes["NA5_M5_K10"]


def test_ood_budget_structures_absent_from_default_distribution():
    """E6: n_atoms=5, max_atoms_per_species=5, n_species=10 vs 500 default-budget worlds."""
    ood_cfg = budget(n_atoms=5, max_atoms_per_species=5, n_species=10)
    default = chems(WorldConfig(), 500)
    ood = chems(ood_cfg, 200, offset=10 ** 6)
    # the fingerprint named in the acceptance criterion: sorted (n_reactants, n_products, catalysed) + comp sizes
    seen_simple = {fp.simple_fingerprint(c) for c in default}
    assert all(fp.simple_fingerprint(c) not in seen_simple for c in ood)
    # stronger, independent of species count: the multiset of reaction motifs alone
    seen_motif_sets = {fp.world_fingerprint(c)[0] for c in default}
    with_rx = [c for c in ood if c["rx_reactants"].shape[0] > 0]
    novel_sets = sum(fp.world_fingerprint(c)[0] not in seen_motif_sets for c in with_rx)
    default_motifs = motifs(default)
    novel_motif_worlds = sum(any(fp.reaction_motif(c, r) not in default_motifs
                                 for r in range(c["rx_reactants"].shape[0])) for c in with_rx)
    ood_only = motifs(ood) - default_motifs
    print(f"OOD worlds with reactions: {len(with_rx)}/200; motif multiset unseen in default: {novel_sets}; "
          f"containing a never-seen reaction motif: {novel_motif_worlds}; OOD-only motifs: {len(ood_only)} "
          f"(default vocabulary {len(default_motifs)})")
    assert len(with_rx) >= 100
    assert novel_sets >= 0.75 * len(with_rx)
    assert novel_motif_worlds >= 0.5 * len(with_rx)
    assert len(ood_only) > len(default_motifs)


def test_reaction_set_contains_reverse_pairs_and_all_shapes():
    """No template list: synthesis (2->1), decomposition (1->2), exchange (2->2), dimerisation (2A->B) all arise
    from compositions alone, and every reverse of a candidate is a candidate."""
    shapes = set()
    for c in chems(budget(n_species=10, n_reactions=40), 100):
        for r in range(c["rx_reactants"].shape[0]):
            reac, prod = c["rx_reactants"][r], c["rx_products"][r]
            shapes.add((int(reac.sum()), int(prod.sum()), int(reac.max()), int(prod.max())))
    assert {(2, 1, 1, 1), (1, 2, 1, 1), (2, 2, 1, 1), (2, 1, 2, 1), (1, 2, 1, 2)} <= shapes
    for c in chems(WorldConfig(), 30):
        cands = set(enumerate_candidates(c["species_comp"], 2))
        assert all((p, r) in cands for r, p in cands)

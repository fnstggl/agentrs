"""Is E6 'structural novelty' real or a fingerprint artefact?"""
import dataclasses, json, collections
import numpy as np
from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.gen import fingerprint as fp
from crucible6.gen.chemistry import generate_chemistry

def budget(**kw): return WorldConfig(chemistry=dataclasses.replace(ChemistryBudget(), **kw))
def chems(cfg, n, off=0): return [generate_chemistry(cfg, off + s) for s in range(n)]

def shape_motif(c, r):
    """Rewrite shape only: (reactant coeff pattern, product coeff pattern, catalysed) - no composition sizes."""
    reac, prod = c["rx_reactants"][r], c["rx_products"][r]
    return (tuple(sorted(int(x) for x in reac[reac > 0])), tuple(sorted(int(x) for x in prod[prod > 0])),
            int(c["rx_catalyst"][r] != -1))

def active_topology(c, rounds=4):
    """WL hash of the reaction graph restricted to species that take part in some reaction."""
    K, R = c["species_comp"].shape[0], c["rx_reactants"].shape[0]
    used = sorted({k for r in range(R) for k in range(K) if c["rx_reactants"][r, k] or c["rx_products"][r, k]
                   or c["rx_catalyst"][r] == k})
    sub = dict(c)
    idx = {k: i for i, k in enumerate(used)}
    sub["species_comp"] = c["species_comp"][used]
    sub["rx_reactants"] = c["rx_reactants"][:, used]
    sub["rx_products"] = c["rx_products"][:, used]
    sub["rx_catalyst"] = np.array([idx.get(int(x), -1) if x >= 0 else -1 for x in c["rx_catalyst"]])
    return fp.topology_hash(sub, rounds)

default = chems(WorldConfig(), 500)
out = {}
for name, cfg in [("ood_NA5_M5_K10 (the E6 test)", budget(n_atoms=5, max_atoms_per_species=5, n_species=10)),
                  ("ood_NA5_M5_K6 (same K as default)", budget(n_atoms=5, max_atoms_per_species=5)),
                  ("ood_NA3_M3_K6_R8 other seeds (control: same budget!)", WorldConfig())]:
    ood = chems(cfg, 200, 10 ** 6)
    with_rx = [c for c in ood if c["rx_reactants"].shape[0] > 0]
    dmot = {fp.reaction_motif(c, r) for c in default for r in range(c["rx_reactants"].shape[0])}
    dshape = {shape_motif(c, r) for c in default for r in range(c["rx_reactants"].shape[0])}
    oshape = {shape_motif(c, r) for c in ood for r in range(c["rx_reactants"].shape[0])}
    dtop = {fp.topology_hash(c) for c in default}
    dact = {active_topology(c) for c in default}
    out[name] = {
        "ood_worlds_with_reactions": len(with_rx),
        "simple_fingerprint_unseen (test criterion)": sum(fp.simple_fingerprint(c) not in {fp.simple_fingerprint(d) for d in default} for c in ood),
        "worlds_with_unseen_motif_incl_sizes (test criterion)": sum(any(fp.reaction_motif(c, r) not in dmot for r in range(c["rx_reactants"].shape[0])) for c in with_rx),
        "rewrite_shapes_default": len(dshape), "rewrite_shapes_ood": len(oshape),
        "ood_only_rewrite_shapes": sorted(map(str, oshape - dshape)),
        "topology_unseen_incl_isolated_species": sum(fp.topology_hash(c) not in dtop for c in with_rx),
        "active_topology_unseen": sum(active_topology(c) not in dact for c in with_rx),
        "distinct_active_topologies_in_500_default": len(dact),
    }
print(json.dumps(out, indent=1))

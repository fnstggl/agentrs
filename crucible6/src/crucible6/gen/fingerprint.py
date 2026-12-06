"""Structural fingerprints of generated chemistries (for variety reports and the E6 out-of-distribution test).

* ``reaction_motif``: (reactant units, product units, catalysed, sorted reactant composition sizes with
  coefficients, sorted product composition sizes with coefficients).
* ``world_fingerprint``: sorted multiset of reaction motifs plus the sorted species composition sizes.
* ``topology_hash``: an isomorphism-invariant hash (Weisfeiler-Lehman refinement, 4 rounds) of the bipartite
  species/reaction graph with edge labels (reactant coeff, product coeff, catalyst); it ignores compositions and
  energies. Equal graphs always hash equal; distinct hashes are distinct topologies, so counts of distinct hashes
  are a lower bound on the number of isomorphism classes.
All take a params-like dict with species_comp and rx_* fields (gen.generate or gen.chemistry.generate_chemistry).
"""
from __future__ import annotations

import hashlib

import numpy as np


def reaction_motif(params: dict, r: int) -> tuple:
    size = params["species_comp"].sum(axis=1)
    reac, prod = params["rx_reactants"][r], params["rx_products"][r]
    rs = tuple(sorted((int(size[k]), int(reac[k])) for k in np.flatnonzero(reac)))
    ps = tuple(sorted((int(size[k]), int(prod[k])) for k in np.flatnonzero(prod)))
    return (int(reac.sum()), int(prod.sum()), int(params["rx_catalyst"][r] != -1), rs, ps)


def world_fingerprint(params: dict) -> tuple:
    motifs = tuple(sorted(reaction_motif(params, r) for r in range(params["rx_reactants"].shape[0])))
    sizes = tuple(sorted(int(x) for x in params["species_comp"].sum(axis=1)))
    return motifs, sizes


def simple_fingerprint(params: dict) -> tuple:
    """Sorted multiset of (n_reactant units, n_product units, catalysed) plus sorted composition sizes."""
    R = params["rx_reactants"].shape[0]
    rx = tuple(sorted((int(params["rx_reactants"][r].sum()), int(params["rx_products"][r].sum()),
                       int(params["rx_catalyst"][r] != -1)) for r in range(R)))
    return rx, tuple(sorted(int(x) for x in params["species_comp"].sum(axis=1)))


def _h(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def topology_hash(params: dict, rounds: int = 4) -> str:
    K = params["species_comp"].shape[0]
    R = params["rx_reactants"].shape[0]
    # nodes 0..K-1 species, K..K+R-1 reactions; adjacency with edge labels
    adj: list[list[tuple[str, int]]] = [[] for _ in range(K + R)]
    for r in range(R):
        rn = K + r
        for k in range(K):
            c = int(params["rx_reactants"][r, k])
            if c:
                adj[rn].append((f"in{c}", k)); adj[k].append((f"in{c}", rn))
            c = int(params["rx_products"][r, k])
            if c:
                adj[rn].append((f"out{c}", k)); adj[k].append((f"out{c}", rn))
        cat = int(params["rx_catalyst"][r])
        if cat != -1:
            adj[rn].append(("cat", cat)); adj[cat].append(("cat", rn))
    labels = ["S"] * K + [f"R{int(params['rx_catalyst'][r] != -1)}" for r in range(R)]
    for _ in range(rounds):
        labels = [_h((labels[v], tuple(sorted((e, labels[u]) for e, u in adj[v])))) for v in range(K + R)]
    # species that take part in no reaction are part of the topology too (isolated nodes)
    return _h(tuple(sorted(labels)))

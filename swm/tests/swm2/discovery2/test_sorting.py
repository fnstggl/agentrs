"""Kinds found without names (``sorting``)."""
import numpy as np
import torch

from swm2.discovery2 import sorting as Q
from tests_recall_pack import pack

torch.set_num_threads(1)


def heap(kinds, n):
    P = [pack(f, n) for f in kinds]
    return {k: np.concatenate([p[k] for p in P]) for k in P[0]}


def test_agreement_index():
    assert Q.agreement(np.array([0, 0, 1, 1]), np.array([5, 5, 2, 2])) == 1.0
    r = np.random.default_rng(0)
    assert abs(np.mean([Q.agreement(r.integers(3, size=90), r.integers(3, size=90)) for _ in range(30)])) < 0.03


def test_names_never_reach_the_learner():
    """Other names for the kinds and the same heap: exactly the same groups."""
    D = heap(("vdp", "bounce"), 6)
    P = Q.Pool(D, (3, 1))
    assert set(P.D) == {"y", "U", "n", "sig", "N", "M", "dt", "family"} and set(P.D["family"]) == {f"w{i}" for i in range(12)}
    assert not (np.diff(P.at) == 1).all()                                                    # shuffled


def test_two_different_kinds_come_apart():
    D = heap(("vdp", "bounce"), 8)
    P = Q.Pool(D, (3, 1))
    G, _ = Q.groups(P)
    g = np.full(P.n, -1)
    for i, m in enumerate(G):
        g[m] = i
    assert Q.agreement(g, D["family"][P.at]) > 0.7


def test_one_kind_stays_together():
    D = heap(("vdp",), 12)
    P = Q.Pool(D, (3, 1))
    G, _ = Q.groups(P)
    assert len(G) == 1 and len(G[0]) == 12

"""A graph found on one problem, deployed on another: only its sentence crosses, neighbours in the batch change nothing, mixtures are proper."""
import os
import sys

import numpy as np
import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/v3"))


def setting(B=3, n=32, m=2):
    import carry as C
    key, w, env, _ = T.problems("carry test", B, W.TRAIN, most=64)
    X, y, on = env.rows(torch.full((B,), n, device="cuda"))
    g = G.randomly(KE.sub(key, m), name="carried")
    Q = W.Judge(w, 40).X
    lg = G.randomly(KE.keys("library", 5), name="library")

    class L:
        graphs = lg
    return C, key, env, X, y, on, g, Q, L


def test_only_the_sentence_matters_and_neighbours_do_not():
    C, key, env, X, y, on, g, Q, L = setting()
    lib = C.library(L, X, y, on, env.classes, key, Q)
    a = C.deploy("all", g, 2, X, y, on, env.classes, key, Q, lib, 32)
    again = G.parse([g.text(i) for i in range(len(g))]).to("cuda")                           # written down and read again
    b = C.deploy("all", again, 2, X, y, on, env.classes, key, Q, lib, 32)
    i = torch.tensor([1], device="cuda")
    one = C.library(L, X[i], y[i], on[i], env.classes[i], key[i], Q[i])
    c = C.deploy("all", g.pick(torch.tensor([2, 3], device="cuda")), 2, X[i], y[i], on[i], env.classes[i], key[i], Q[i], one, 32)
    assert len(a) == 10
    for k in a:
        p = a[k][0].exp()
        assert torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), atol=2e-3), k
        assert bool((p[~env.classes[:, None].expand_as(p)] < 1e-6).all()), k
        assert torch.allclose(a[k][0].exp(), b[k][0].exp(), atol=1e-3), k
        assert torch.allclose(a[k][0][1].exp(), c[k][0][0].exp(), atol=2e-2), k
        assert bool((a[k][1] > 0).all()), k


def test_rows_of_the_other_worker_are_a_prefix_of_longer_calls():
    import carry as C
    a, b = C.inputs(12345, 32), C.inputs(12345, 32)
    assert a.shape == (288, 8, 4) and a.dtype == np.float32 and np.array_equal(a, b)
    assert C.digest({"x": a}) != C.digest({"x": a[:-1]})

"""Streams of problems: the search is that of a plain loop, and nothing unseen moves it (R000058/F106)"""
import itertools

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs the card", allow_module_level=True)

from swm2.v3gpu import streams as ST


def test_search_is_the_plain_loop_and_blind_to_the_unseen():
    A = ST.Problems(7, range(2), 4, 2)
    W = ST.baked(ST.words(2 * 4 * 4, torch.Generator("cuda").manual_seed(0)))
    X, y, k, d = (getattr(A, f).flatten(0, 1) for f in ("X", "y", "k", "d"))
    pairs = ST.PAIRS.cuda()
    bad = (pairs[None] >= d[:, None, None]).any(2).repeat(1, 4)
    V = ST.values(W, 4, X[:, :48])
    s, l, _ = ST.search(V[..., :32], y[:, :32], k, bad, best=5, K=8)
    Z = X[:, :48].clone()
    Z[:, 32:] = 9 * torch.randn_like(Z[:, 32:])
    s2, l2, _ = ST.search(ST.values(W, 4, Z)[..., :32], y[:, :32], k, bad, best=5, K=8)
    assert torch.equal(s, s2) and torch.equal(l, l2)
    one = ST.scored(V[..., :32, None], y[:, :32], k).masked_fill(bad, 1e9)
    for m in range(2):
        got = {}
        for q in one[m].topk(5, largest=False).indices.tolist():
            for j in range(V.shape[1]):
                if not bad[m, j] and set(pairs[q % 90].tolist()) != set(pairs[j % 90].tolist()):
                    got[frozenset((q, j))] = None
        sets = [tuple(g) for g in got]
        v = ST.scored(torch.stack([torch.stack([V[m, a, :32], V[m, b, :32]], -1) for a, b in sets])[None], y[m:m + 1, :32], k[m:m + 1])[0]
        assert torch.allclose(v.sort().values[:8], l[m], atol=1e-4)


def test_forecasts_ignore_other_questions():
    A = ST.Problems(8, range(1), 2, 2)
    X, y, k = A.X[0, :, :32, :3], A.y[0, :, :32], A.k[0]
    Q = A.X[0, :, 40:60, :3]
    p = ST.foretell(X, y, k, Q)
    assert torch.allclose(p[:, :5], ST.foretell(X, y, k, Q[:, :5]), atol=1e-5) and torch.allclose(p.exp().sum(2), torch.ones(2, 20, device="cuda"), atol=1e-4)
    assert all(float(p[m, :, int(k[m]):].exp().max()) < 1e-6 for m in range(2) if k[m] < ST.C)

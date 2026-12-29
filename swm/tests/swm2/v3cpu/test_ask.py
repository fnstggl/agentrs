"""Buying rows for the sake of an operation: labels only for money, the same first rows for everybody, contradiction and not mere spread, a forecast that agrees with the evidence used elsewhere"""
import numpy as np
import pytest
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import ask as AS
from swm2.v3cpu import invent as IN
from swm2.v3cpu import lives as LI
from swm2.v3cpu import programs as PG
from swm2.v3cpu import space as SP


@pytest.fixture(scope="module")
def space():
    torch.manual_seed(0)
    return SP.train(0, steps=300, d=6, width=48).eval()


def problem(seed=0):
    pairs, d, P = AS.world(("test ask", seed), "length", E.TRAIN_FAM, 2)
    return pairs, P[0]


def rivals(space, pairs, seed=0):
    C = AS.Candidates(space, seed, many=40)
    C.origin(pairs)
    return C, C.few()


def test_a_label_not_bought_changes_nothing(space):
    pairs, (X, y, k) = problem()
    _, R = rivals(space, pairs)
    for arm in AS.ARMS:
        h = AS.Host(y[:AS.POOL])
        at, got = AS.buy(arm, space, X[:AS.POOL], k, h, pairs, R, np.random.default_rng(1))
        z = (y[:AS.POOL] + 1) % k
        z[at] = got
        again, _ = AS.buy(arm, space, X[:AS.POOL], k, AS.Host(z), pairs, R, np.random.default_rng(1))
        assert (at == again).all() and len(set(at.tolist())) == AS.ROWS == len(h.sold) and (got == y[at]).all()
        with pytest.raises(ValueError):
            h.buy(int(at[0]))
        first = AS.buy("chance", space, X[:AS.POOL], k, AS.Host(y[:AS.POOL]), pairs, None, np.random.default_rng(1))[0][:AS.FIRST]
        assert (at[:AS.FIRST] == first).all()


def test_forecast_is_the_model_behind_the_evidence(space):
    pairs, (X, y, k) = problem(1)
    V = AS.values(space, torch.randn(3, space.d), X, pairs)[:, 0]
    at = torch.arange(20)
    p = AS.forecast(V, at, y[:20], k)
    assert p.shape == (3, len(X), k) and torch.allclose(p.sum(-1), torch.ones(3, len(X)), atol=1e-4)
    near = p[:, at].argmax(-1).numpy() == y[:20]
    assert near.mean() > 1 / k


def test_rivals_that_agree_have_nothing_to_ask(space):
    pairs, (X, y, k) = problem(2)
    z = torch.randn(1, space.d).expand(8, -1)
    V = AS.values(space, z, X[:AS.POOL], pairs)[:, 0]
    p = AS.forecast(V, torch.arange(8), y[:8], k)
    assert float((AS.entropy(p.mean(0)) - AS.entropy(p).mean(0)).abs().max()) < 1e-4 and float(AS.entropy(p.mean(0)).max()) > .1


def test_candidates_come_to_prefer_the_right_operation(space):
    """Rank correlation with the true operation, averaged over histories: sign and scale of an operation mean nothing"""
    from scipy import stats
    G = np.random.default_rng(0).normal(size=(400, 2)).astype(np.float32)
    f = lambda C: float(np.mean([abs(stats.spearmanr(space(torch.as_tensor(G), z).numpy(), np.hypot(*G.T))[0]) for z in C.few()[0]]))
    before, after = [], []
    for s in range(3):
        pairs, d, P = AS.world(("test ask", 5 + s), "length", E.TRAIN_FAM, 4)
        C = AS.Candidates(space, s, many=100)
        C.origin(pairs)
        before.append(f(C))
        for X, y, k in P:
            C.learn(X[:AS.ROWS], y[:AS.ROWS], k)
        after.append(f(C))
    assert np.mean(after) > np.mean(before) + .1
    n = len(C.weights())
    C.near(C.Z[int(C.weights().argmax())])
    assert len(C.weights()) == 2 * 100 + 1 and n == 200

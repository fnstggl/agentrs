import sys

import numpy as np
import torch

sys.path.insert(0, "experiments/swm3/investigation")
from swm2.investigation import trials as T


def test_training_side_by_side_is_training_alone():
    """A rule gives the same network whether 256 or 3 are trained next to each other, for all kinds of networks; and other seeds give others"""
    R = T.rules()
    for kind in ("teacher", "clusters", "digits", "sequence"):
        t = T.Target(kind, ("test", 0))
        t.steps = 12
        a, b = t.experiment(R, np.array([3, 50, 200]), 0), t.experiment(R, np.array([200, 7]), 0)
        assert np.allclose(a[0][2], b[0][0], atol=2e-3) and np.allclose(a[1][2], b[1][0], atol=2e-3)
        assert not np.allclose(a[0], t.experiment(R, np.array([3, 50, 200]), 1)[0])


def test_plain_descent_is_descent():
    t, R = T.Target("clusters", ("test", 1)), T.rules(1)
    t.steps, t.act = 5, "tanh"
    for k, v in dict(norm=0, lr=-1.0, momentum=0.0, nesterov=0, decay=-9.0, warm=0.0, end=1.0, gain=0.0, average=0).items():
        R[k] = np.array([v])
    got = t.experiment(R, np.array([0]), 0)
    g = torch.Generator().manual_seed(int(T.S.rng("trials", "run", *t.key, 0).integers(2 ** 31)))
    P = [p[0].clone().requires_grad_() for p in t.start(g, torch.ones(1))]
    for _ in range(5):
        i = torch.randint(0, t.train, (t.batch,), generator=g)
        t.loss([p[None] for p in P], t.X[i], t.y[i]).sum().backward()
        with torch.no_grad():
            for p in P:
                p -= 0.1 * p.grad
                p.grad = None
    n = t.train
    with torch.no_grad():
        want = np.log((float(t.loss([p[None] for p in P], t.X[n:n + 256], t.y[n:n + 256])) + 1e-6) / t.zero)
    assert abs(got[0][0] - want) < 1e-3


def made(count, seed=0, spread=0.3):
    """Targets on which rules 0..9 are good and the others bad"""
    r = np.random.default_rng(seed)
    m = np.where(np.arange(T.C) < 10, -1.0, 0.2) + 0.3 * r.normal(size=T.C)
    return m + 0.5 * r.normal(size=(count, 1)) + spread * r.normal(size=(count, T.C)), m


def test_own_choice_finds_good_rules_sooner_than_random_choice():
    V, m = made(80)
    r = lambda: np.random.default_rng(1)
    own, rnd = T.collect(V, 16, r=r()), T.collect(V, 16, "random", r=r())
    assert all(len(set(ix)) == 16 for ix, _ in own)
    late = lambda E: np.mean([m[ix].mean() for ix, _ in E[-20:]])
    assert late(own) < late(rnd) - 0.3
    assert m[T.portfolio(T.filled(own)).order[0]] < np.sort(m)[4]
    stuck = T.collect(V, 16, r=r(), frozen=5)
    assert late(own) < late(stuck)                                                           # what it learns improves how it investigates
    dealt = np.array([np.random.default_rng(i).permutation(v) for i, v in enumerate(V)])
    assert abs(late(T.collect(dealt, 16, r=r())) - m.mean()) < 0.25                          # false outcomes teach nothing


def test_choices_never_read_what_was_not_paid_for():
    V, _ = made(30)
    E = T.collect(V, 16, r=np.random.default_rng(2))
    W = np.full(V.shape, 1e9)
    for i, (ix, _) in enumerate(E):
        W[i, ix] = V[i, ix]
    F = T.collect(W, 16, r=np.random.default_rng(2))
    assert all((a == b).all() and np.allclose(x, y) for (a, x), (b, y) in zip(E, F))
    who, used = T.elimination(V, 480 * 3)
    assert used <= 1440 and len(set(who.order)) == 16


def test_list_and_neighbours():
    V = np.full((4, T.C), 0.0)
    V[:2, 5], V[2:, 9], V[:, 7] = -1.0, -0.9, -0.6                                            # 7 is good everywhere, 5 and 9 each on half
    p = T.portfolio(V)
    assert p.order[:3] == [7, 5, 9] and len(set(p.order)) == 16
    n = T.Neighbours(V)
    assert n.weights([5], [-1.0])[:2].sum() > 0.8 and n.next([5], [0.0]) == 9                # after seeing that 5 fails it is a target of the other sort
    assert T.investigate(p, lambda c, k: V[3, c])[2][3] == 9

"""Scales learned from one's own computations (sums.py): the split tells sums from others, the language is counted, a sum is found and priced as a proper belief, nothing later is read"""
import itertools
import math

import numpy as np
import torch

from swm2.v3cpu import formulas as FM, readers as RE, single as SI, sums as SU

back = lambda u: 3 + 1.1547 * u
SCORE = lambda f, m: (lambda s: lambda x: (f(x) - s.mean()) / s.std())(f(torch.rand(4000, m, generator=torch.Generator().manual_seed(1)) * 3.464 - 1.732))
PRODUCT = SCORE(lambda x: back(x[..., 0]) * back(x[..., 1]) / back(x[..., 2]) ** 2, 3)
NOSUM = SCORE(lambda x: x[..., 0] * x[..., 1], 2)


def test_split_finds_the_logarithm_behind_a_product_and_refuses_what_is_no_sum():
    told, p, w = SU.split(PRODUCT, 3)
    assert told > .97 and int(w.abs().argmax()) == 2
    assert np.allclose((w / w[0]).numpy(), [1, 1, -2], atol=.3)
    u = torch.linspace(-1.73, 1.73, 200)
    for q in p:
        assert np.corrcoef(SU.curve(q, u), torch.log(back(u)))[0, 1] > .995
    assert SU.split(NOSUM, 2)[0] < .95                                                       # free curves tell part of it; below the bound of ``Language.learned``


def test_language_counts_what_it_met():
    L = SU.Language.learned([SU.split(PRODUCT, 3), SU.split(NOSUM, 2)], kinds=2)
    assert int(L.length.argmax()) == 2 and math.isclose(float(L.use.exp().sum()), 1, abs_tol=1e-5) and math.isclose(float(L.weight.exp().sum()), 1, abs_tol=1e-5)
    assert len(SU.Language.learned([SU.split(NOSUM, 2)]).scales) == 1                          # nothing learned: plain columns


def test_the_price_is_a_proper_belief():
    """All sums of one and two terms on three columns: no more than the chance of their lengths, no less than what the ratios outside the list of weights take away"""
    g = np.random.default_rng(0)
    L = SU.Language(SU.person().scales[:2], [3, 1], [5, 3, 1, 1, 1, 0], [2, 4])
    Q = SU.Sums(L, g.normal(0, 1, (6, 3)), g.integers(0, 2, 6), 2)
    one = [((c, a, 1.),) for c in range(3) for a in range(2)]
    assert math.isclose(sum(math.exp(Q.price(h)) for h in one), float(L.length[0].exp()), rel_tol=1e-5)
    two = {}
    for c, d in itertools.combinations(range(3), 2):
        for a, b in itertools.product(range(2), repeat=2):
            for w in SU.WEIGHTS:
                h = ((c, a, 1.), (d, b, w))
                two[h] = math.exp(Q.price(h))
    assert math.isclose(sum(two.values()), float(L.length[1].exp()), rel_tol=1e-4)


def test_a_new_sum_is_found_and_the_belief_reads_no_later_label():
    X, y, k, t, at = FM.problem("I.12.4", ("sums",), noises=(0.,), cuts="varied")              # q r / r^3 : never shown
    U = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
    out = []
    for z in (y, np.r_[y[:64], np.zeros(len(y) - 64, int)]):
        M = SI.Mind({}, SU.person(), U[:64], z[:64], k)
        H = M.search()
        w, P = M.forecasts(H, U[512:900])
        out.append(np.einsum("h,hrk->rk", w, P))
        h = M.lock(H, U[300:400])
        assert {c for c, *_ in h[1]} <= set(at.tolist())
        F = M.reading(h, U[:64], z, U[512:900], (16, 64))
        assert F.shape == (2, 388, k) and np.allclose(F[1], M.tell(h, U[512:900]), atol=1e-6)
        C, c = M.cut(h)
        assert [q[0] for q in c[1]] == [q[0] for q in h[1]] and not np.allclose(C.tell(c, U[512:900]), F[1])
    assert np.allclose(*out) and np.allclose(out[0].sum(1), 1, atol=1e-5)
    assert -np.log(np.maximum(out[0][np.arange(388), y[512:900]], 1e-4)).mean() < .45

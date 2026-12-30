import numpy as np
import pytest
import torch

from swm2.v3cpu import correction as CO, readers as RE


def world(n, m, bump, seed=0, k=3):
    """Classes from x0 plus ``bump`` times a smooth function of both columns"""
    r = np.random.default_rng(seed)
    U = r.uniform(-1.732, 1.732, (n + m, 2))
    v = U[:, 0] + bump * np.sin(1.8 * U[:, 1]) * np.cos(1.3 * U[:, 0])
    y = np.searchsorted(np.quantile(v, np.arange(1, k) / k), v)
    return U, y, k


@pytest.mark.parametrize("resample", (False, True))
def test_the_sampler_agrees_with_weighing_draws_from_the_prior(resample):
    """Eight labels, two theories: shares of theories and of modes against 60,000 draws of everything from the prior, weighed by the exact chance of the labels"""
    torch.set_num_threads(1)
    U, y, k = world(8, 6, 1.)
    M = CO.Corrected(np.stack([U[:8, 0], U[:8, 1]]), np.stack([U[8:, 0], U[8:, 1]]), [(0, 1), (0, 1)], np.log([.5, .5]), U[:8], U[8:], y[:8], k, "sum", chains=64, seed=1, resample=resample)
    P, share, who = M.forecasts(warm=20, steps=120, every=10)
    g, Q = torch.Generator().manual_seed(5), 60000
    h, m = torch.multinomial(M.logp.exp(), Q, True, generator=g), torch.multinomial(M.prior.exp(), Q, True, generator=g)
    w = M.like(h, m, torch.randn(Q, 8, generator=g, dtype=torch.float64))
    chance = float(torch.logsumexp(w, 0)) - np.log(Q)
    w = torch.softmax(w, 0)
    true = torch.zeros(len(M.M), dtype=torch.float64).index_add(0, m, w)
    kinds = lambda s: np.array([s[0], s[1:13].sum(), s[13:].sum()])
    assert 1 / float((w ** 2).sum()) > 500
    assert np.abs(kinds(share) - kinds(true.numpy())).max() < .06 and abs(who[0] - float(w[h == 0].sum())) < .06
    assert np.allclose(P.sum(1), 1) and abs(M.evidence - chance) < .3                        # the chance of all labels, from the heating


def test_theory_alone_is_the_ordinary_mixture():
    U, y, k = world(24, 200, 0.)
    V = np.stack([U[:, 0], U[:, 0] + .5 * U[:, 1], U[:, 1]])
    M = CO.Corrected(V[:, :24], V[:, 24:], [(0,), (0, 1), (1,)], np.log([.2, .4, .4]), U[:24], U[24:], y[:24], k, "theory", chains=32, seed=2)
    P, _, who = M.forecasts(warm=10, steps=60)
    H = RE.Heard(y[:24], k)
    w = H.evidence(torch.tensor(V[:, :24])).double() + M.logp
    w = torch.softmax(w, 0)
    Q = sum(float(w[i]) * H.tell(torch.tensor(V[i, :24]), torch.tensor(V[i, 24:]))[0].double().numpy() for i in range(3))
    assert np.abs(who - w.numpy()).max() < .06 and np.abs(P - Q).max() < .06


def test_a_wrong_theory_is_corrected_and_a_true_one_is_left_alone():
    loss = {}
    for bump in (0., 1.2):
        for s in range(3):
            U, y, k = world(96, 400, bump, seed=s)
            for kind in ("theory", "either", "sum"):
                M = CO.Corrected(U[None, :96, 0], U[None, 96:, 0], [(0, 1)], [0.], U[:96], U[96:], y[:96], k, kind, chains=12, seed=s)
                P, share, _ = M.forecasts(warm=25, steps=25)
                loss[bump, kind, s] = -np.log(np.maximum(P[np.arange(400), y[96:]], 1e-4)).mean()
    mean = lambda b, q: np.mean([loss[b, q, s] for s in range(3)])
    assert mean(1.2, "sum") < mean(1.2, "theory") - .1 and mean(1.2, "sum") < mean(1.2, "either") + .01 and mean(0., "sum") < mean(0., "theory") + .03

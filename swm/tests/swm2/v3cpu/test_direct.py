import numpy as np
import torch

from swm2.v3cpu import chains as CH, direct as DI, formulas as FM, book as BK, sums as SU


def test_the_chance_is_the_readers_and_its_slope_is_right():
    r = np.random.default_rng(0)
    v = torch.tensor(r.normal(size=48), dtype=torch.float64)
    for k in (2, 3, 5):
        y = np.searchsorted(np.quantile(v, np.arange(1, k) / k), v.numpy() + .2 * r.normal(size=48))
        h = CH.RE.Heard(y, k)
        mid = CH.RE.MID[CH.RE.place(v)]                                                      # in the middle of a place both are the same
        assert abs(float(DI.chance(h, mid)) - float(h.evidence(mid[None].float())[0])) < 1e-4
        x = v.clone().requires_grad_(True)
        DI.chance(h, x).backward()
        i = int(x.grad.abs().argmax())
        d = torch.zeros(48, dtype=torch.float64)
        d[i] = 1e-6
        assert abs(float(DI.chance(h, v + d) - DI.chance(h, v - d)) / 2e-6 - float(x.grad[i])) < 1e-3 * abs(float(x.grad[i]))


def test_curves_rise_on_labels_alone():
    """Products of two columns: from straight scales the shared curve bends towards the logarithm, by 64 labels a problem and nothing else"""
    torch.set_num_threads(1)
    P = {}
    for i in range(8):
        X, y, k, _, _ = FM.problem("I.12.1", ("direct", i), cuts="even", noises=(0.,))
        P[i] = BK.unit(X)[:64], y[:64], k
    line = CH.Grammar(SU.unit(SU.KNOTS[None] * 1.)[0], torch.zeros(0, 25))
    said, minds = DI.explained(P, line)
    S, B, log = DI.climb(minds, said, line.scales, torch.zeros(0, 25), steps=80, part=8)
    u = torch.linspace(-1.7, 1.7, 50)
    like = lambda s: abs(np.corrcoef(SU.curve(s[0][None], u[None])[0].numpy(), np.log(3 + 2 / 3 ** .5 * u.numpy()))[0, 1])
    assert np.mean(log[-10:]) > np.mean(log[:10]) and like(S) > like(line.scales) + .5 * (1 - like(line.scales))

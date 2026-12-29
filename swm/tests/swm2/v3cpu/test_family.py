"""A prior over operations that learns: nothing met, nothing changed; a cluster is noticed, scattered points are not believed; the same number of starts for everybody"""
import math

import numpy as np
import pytest
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import family as FA
from swm2.v3cpu import lives as LI
from swm2.v3cpu import space as SP


def test_without_points_it_is_the_old_prior():
    p, z = FA.Prior(5), torch.randn(7, 5)
    assert torch.allclose(p.log(z), -.5 * (z ** 2).sum(1) - 2.5 * math.log(2 * math.pi)) and p.share == 0
    g = lambda: torch.Generator().manual_seed(3)
    assert torch.equal(p.draw(9, g()), torch.randn(9, 5, generator=g()))


def test_a_cluster_is_noticed_and_scatter_is_not():
    g = torch.Generator().manual_seed(0)
    c = torch.randn(5, generator=g)
    near, far = FA.Prior(5, list(c + .2 * torch.randn(12, 5, generator=g))), FA.Prior(5, list(torch.randn(12, 5, generator=g)))
    assert near.share >= .75 and near.width <= .4 and near.log(c[None]) > FA.Prior(5).log(c[None]) + 2
    assert far.share <= .5
    z = near.draw(200, torch.Generator().manual_seed(1))
    assert len(z) == 200 and ((z - c).norm(dim=1) < 2).float().mean() > near.share - .1


def test_density_sums_to_one():
    p = FA.Prior(1, [torch.tensor([.5]), torch.tensor([.7]), torch.tensor([.6])])
    x = torch.linspace(-8, 8, 4001)[:, None]
    assert float(torch.exp(p.log(x)).sum() * (x[1] - x[0])) == pytest.approx(1, abs=1e-3)


def test_families_are_new_and_vary():
    r = np.random.default_rng(0)
    x = r.normal(size=(2, 500))
    for f in FA.FAMILIES:
        a, b = FA.member(f, r)(*x), FA.member(f, r)(*x)
        assert np.isfinite(a).all() and a.std() > .05 and abs(np.corrcoef(a, b)[0, 1]) < .999
        assert all(abs(np.corrcoef(a, g(*x))[0, 1]) < .9999 for g in LI.UNKNOWN.values())


def test_a_good_prior_finds_the_operation_with_less():
    torch.manual_seed(0)
    s = SP.train(0, steps=300, d=6, width=48).eval()
    z = torch.randn(6, generator=torch.Generator().manual_seed(4)) * 1.2
    LI.UNKNOWN["test member"] = SP.Point(s, z)
    try:
        O = FA.lived(("test family", 0), "test member", E.TRAIN_FAM, 1, T=2)
    finally:
        del LI.UNKNOWN["test member"]
    x = torch.randn(300, 2, generator=torch.Generator().manual_seed(1))
    like = lambda w: abs(np.corrcoef(s(x, w.z).numpy(), s(x, z).numpy())[0, 1])
    told = FA.Prior(6, [z + .1 * torch.randn(6) for _ in range(6)])
    assert like(FA.invent(s, O, told, 0, tries=60, steps=10)) >= like(FA.invent(s, O, FA.Prior(6), 0, tries=60, steps=10)) - .02 and like(FA.invent(s, O, told, 0, tries=60, steps=10)) > .9

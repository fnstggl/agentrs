"""Labels bought one by one."""
import pytest
import torch

from swm2.v3gpu import keyed as KE, shop as SH, worlds as W


def test_only_what_was_bought_has_an_answer():
    key = KE.keys("shop", 3)
    w = W.World(key, W.TRAIN, (0.0,))
    s = SH.Shop(w, 50)
    s.buy(torch.arange(10, device="cuda").expand(3, -1), blind=True)
    j = SH.drawn(torch.rand(3, 50, device="cuda"), s.free(), 7, key, "a")
    assert bool((j >= 10).all())
    s.buy(j)
    n = torch.full((3,), 17, device="cuda")
    X, y, on = s.rows(n)
    assert torch.equal(X[1, 10:], s.X[1, j[1]]) and torch.equal(y[2, 10:], s._y[2, j[2]]) and bool(on.all())
    assert int(s.free().sum()) == 3 * 33 and s.most == 17
    with pytest.raises(ValueError):
        s.buy(j[:, :1])
    with pytest.raises(ValueError):
        s.rows(n + 1)
    s.hold(0.25, key)
    assert s.back.sum(1).tolist() == [4.0] * 3 and float((s.back * ~s.chance).sum()) == 0


def test_answers_that_were_not_bought_change_nothing():
    key = KE.keys("shop2", 2)
    s = SH.Shop(W.World(key, W.TRAIN, (0.0,)), 40)
    s.buy(torch.arange(8, device="cuda").expand(2, -1), blind=True)
    n = torch.full((2,), 8, device="cuda")
    before = s.rows(n)
    s._y[:, 8:] = (s._y[:, 8:] + 1) % 2
    assert all(torch.equal(a, b) for a, b in zip(before, s.rows(n)))


def test_disagreement_ignores_shared_doubt():
    same = torch.full((1, 4, 1, 2), 0.5).log()
    apart = torch.tensor([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.01, 0.99]]).log().view(1, 4, 1, 2)
    assert float(SH.disagreement(same)) < 1e-6 and float(SH.disagreement(apart)) > 0.5

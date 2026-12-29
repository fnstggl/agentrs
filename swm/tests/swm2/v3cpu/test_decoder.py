import math

import pytest
import torch

from swm2.v3cpu import decoder as DC

ALL = torch.ones(4, dtype=torch.bool)


def corner(grid):
    """The reviewer's four labels: three grid values around 0 on the fine grid, the middle one missing on the coarse grid"""
    u = torch.linspace(-4, 4, grid, dtype=torch.float64)
    left, right = torch.tensor([.45, .45, .05, .05], dtype=torch.float64), torch.tensor([.05, .05, .45, .45], dtype=torch.float64)
    p = torch.where(u[:, None] <= 0, left, torch.where(u[:, None] >= .25, right, torch.full((4,), .25, dtype=torch.float64)))
    return p.log().T[None]                                                                   # [1 row, labels, grid]


def old_fine(v):
    """How round 43's list and process are scored: between the points of the fine grid, not normalised"""
    return -float(DC.between(corner(65)[0, 0], torch.tensor(v, dtype=torch.float64)))


def old_coarse(v):
    """How its net is scored: every second point, normalised"""
    c = corner(65)[..., ::2]
    return -float(DC.said(c, torch.tensor([v], dtype=torch.float64), ALL)[0, 0])


def test_the_two_scorers_of_round_43_differ_on_the_same_hypothesis():
    assert old_fine(.0625) == pytest.approx(1.092401, abs=1e-5) and old_coarse(.0625) == pytest.approx(.980829, abs=1e-5)


def test_one_decoder_ties():
    y, v = torch.tensor([0]), .0625
    a = DC.losses(corner(65), torch.tensor([[v]], dtype=torch.float64), y, ALL)
    for n in (1, 7, 64):                                                                     # the same hypothesis said once or by many with any weights
        b = DC.losses(corner(65), torch.full((n, 1), v, dtype=torch.float64), y, ALL, torch.randn(n, dtype=torch.float64))
        assert abs(float(a - b)) < 1e-12


def test_probabilities():
    g = torch.Generator().manual_seed(0)
    c = torch.randn(5, 4, 65, dtype=torch.float64, generator=g) * 3
    some = torch.tensor([True, True, True, False])
    p = DC.mixed(DC.said(c[None].expand(9, -1, -1, -1), torch.randn(9, 5, dtype=torch.float64, generator=g) * 3, some), torch.randn(9, dtype=torch.float64, generator=g)).exp()
    assert torch.allclose(p.sum(-1), torch.ones(5, dtype=torch.float64)) and float(p[:, 3].abs().max()) == 0
    # a label that does not occur, however likely the curve calls it, changes nothing
    d = c.clone()
    d[:, 3] += 50
    V, y = torch.randn(9, 5, dtype=torch.float64, generator=g), torch.randint(0, 3, (5,), generator=g)
    assert torch.equal(DC.losses(c, V, y, some), DC.losses(d, V, y, some))


def test_paired():
    rows = [{"problem": i, "arm": a, "loss": 1. + (.1 + .01 * (i % 4 == 0)) * (a == "b")} for i in range(64) for a in "ab"]
    m, lo, hi = DC.paired(rows, "a", "b")
    assert m == pytest.approx(.1025, abs=1e-4) and lo <= m <= hi
    with pytest.raises(ValueError):
        DC.paired(rows + rows[:1], "a", "b")
    with pytest.raises(ValueError):
        DC.paired(rows[:-1], "a", "b")
    with pytest.raises(ValueError):
        DC.paired([{**r, "loss": math.nan} for r in rows], "a", "b")

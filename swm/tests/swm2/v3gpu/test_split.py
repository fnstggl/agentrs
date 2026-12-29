"""The two actions of round 38 in bank.deploy, and the averaging the supervisor asked for (R000054/F101, R000055/F103)"""
import os
import sys

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs the card", allow_module_level=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/v3"))
import banked as B
import split as SP
from evidence import pair
from swm2.v3gpu import bank as BK, records as RD, solve as SO, tables as TB


def test_split_reads_each_side_alone():
    g, R, y = SP.invent(908, 2)
    i = torch.arange(10, device="cuda")
    b = B.bench(g, R, i)
    art, _, s = BK.episode(BK.Rule(1., 6, .2, True, keep=.4, trust=.6), b)
    a = BK.deploy(art.swapped(torch.full_like(art.change, 8 * b.T + 2)), b)
    X, l, on = b.bought()
    o, far = b.outside(X), b.outside(b.asked)
    K, Q = (BK.quantities(b.tables, b.slots, art.nodes, art.change * 0, x, w) for x, w in ((X, o), (b.asked, far)))
    for j in range(10):
        for side in (0, 1):
            r, q = (on & (o == bool(side)))[j], (far == bool(side))[j]
            if q.any():
                want = SO.solve(K[j:j + 1, r], Q[j:j + 1, q], l[j:j + 1, r], torch.ones(1, int(r.sum()), dtype=torch.bool, device="cuda"), b.classes[j:j + 1])[1][0]
                assert torch.allclose(want, a[j, q], atol=2e-3), (j, side)
    raw = BK.deploy(art.swapped(torch.full_like(art.change, 8 * b.T + 3)), b)
    assert torch.equal(raw[~far], a[~far]) and not torch.equal(raw[far], a[far])


def test_first_evidence_knows_no_label():
    """The first forecasts, and all that the blind gate sees, stay the same when the labels of the lots are others"""
    g, R, y = SP.invent(908, 2)
    i = torch.arange(10, device="cuda")
    rule, out = BK.Rule(1., 6, .2, True, keep=.4, trust=.6), []
    for replies in (R, (R + 1) % g["k"].cpu().numpy()[:, None, None]):
        b = B.bench(g, replies, i)
        _, tr, s = BK.episode(rule, b)
        out.append(SP.evidence(b, tr, s, .6, False))
    assert torch.equal(out[0][2], out[1][2])
    assert not torch.equal(out[0][1], out[1][1])


def test_average_over_all_kinds_can_turn_the_sign():
    """+.04 outside on each of two twins, -.06 outside on unchanged and unrelated, nothing elsewhere; half of the questions lie outside"""
    torch.manual_seed(0)
    old = torch.rand(40, 5, 256) * .01 + 1
    new = old.clone()
    for kind, gain in ((0, -.06), (1, .04), (2, .04), (3, -.06)):
        new[:, kind, 128:] -= gain
    outside = pair(old[:, 1:3, 128:].mean((1, 2)), new[:, 1:3, 128:].mean((1, 2)))
    everybody = pair(old.mean((1, 2)), new.mean((1, 2)))
    assert outside[1] > 0 and everybody[2] < 0 and abs(everybody[0] + .004) < 1e-4

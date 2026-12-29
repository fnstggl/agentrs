"""Ordered table nodes on the live path (swm2/v3gpu/tables.py)"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3"))
from swm2.v3gpu import episode as E, tables as TB                                             # noqa: E402
from linked import bench, go                                                                  # noqa: E402
from ordered import KINDS, invent                                                             # noqa: E402

g, R, C, y, kind = invent(77, 8)
I = torch.arange(len(R), device="cuda")


def test_the_forecast_and_the_belief_know_only_bought_labels():
    """Labels of lots that are not bought, or not yet, change neither purchases nor forecasts made before"""
    b = bench(g, R, I)
    art, tr, s = go(b, TB.Rule(0.99))
    other = R.copy()
    for i in range(len(R)):
        other[i, int(b.name[i]), 4 * int(b.sold[i]):] = 0                                    # never bought
        other[i, 1 - int(b.name[i])] = 0
    c = bench(g, other, I)
    art2, tr2, s2 = go(c, TB.Rule(0.99))
    assert torch.equal(b.sold, c.sold) and torch.equal(s.belief, s2.belief) and torch.equal(E.deploy(art, b, None, None, y), E.deploy(art2, c, None, None, y))
    third = R.copy()
    third[:, :, :4] = (third[:, :, :4] + 1) % g["k"].cpu().numpy()[:, None, None]
    d = bench(g, third, I)
    assert torch.equal(go(d, TB.Rule(0.99, fixed=True))[1][0].forecast, tr[0].forecast)


def test_nobody_asks_nothing_is_bought():
    b = bench(g, R, I)
    go(b, TB.Rule(0.99))
    assert (b.sold[kind == KINDS.index("no value")] == 0).all() and (b.sold[kind == KINDS.index("roles exchanged")] > 0).all()


def test_routing_of_the_questions_is_a_matter_of_the_same_weights():
    """Inside nothing may change, the symmetric pair nothing anywhere; the order that is right outside must do so"""
    b = bench(g, R, I)
    go(b, TB.Rule(1.0, 6, 0.2, True))
    z = torch.zeros_like(I)
    art = TB.Ordered(b.tables, b.slots, z + 1)
    e, d, s = E.deploy(art, b, None, None, y, fit=z + 1, ask=[z + 1, z, z + 3])
    out = b.outside(b.asked)
    assert torch.equal(e[~out], d[~out]) and (e - s).abs().max() < 1e-3
    m = (kind == KINDS.index("roles exchanged"))
    assert ((d - e) * out)[m].sum() / out[m].sum() > 0.05


def test_the_artifact_goes_by_the_common_door_only():
    b = bench(g, R, I)
    with pytest.raises(AssertionError):
        E.research_episode(object(), b, None, None, policy=TB.Rule())
    with pytest.raises(AssertionError):
        E.deploy(object(), b, None, None, y, fit=I)


def test_another_law_is_read_as_the_donor_reads():
    """R000051: NONE once fell on the turned order. The export must be the donor's order, and inside the rows bought outside must not speak"""
    b = bench(g, R, I)
    go(b, TB.Rule(1.0, 6, 0.2, True))
    z = torch.zeros_like(I)
    none = E.deploy(TB.Ordered(b.tables, b.slots, z + TB.NONE), b, None, None, None)
    assert (none.exp() - E.deploy(TB.Ordered(b.tables, b.slots, z), b, None, None, None).exp()).abs().max() < 1e-4
    a = E.deploy(TB.Ordered(b.tables, b.slots, z + TB.NONE), b, None, None, None, donor=True)
    other = bench(g, (R + 1) % g["k"].cpu().numpy()[:, None, None], I)
    go(other, TB.Rule(1.0, 6, 0.2, True))
    c, out = E.deploy(TB.Ordered(b.tables, b.slots, z + TB.NONE), other, None, None, None, donor=True), b.outside(b.asked)
    assert (a.exp() - c.exp()).abs()[~out].max() < 1e-4 and (a.exp() - c.exp()).abs()[out].max() > 0.1


def test_the_cheap_rule():
    b = bench(g, R, I)
    go(b, TB.Rule(1.0, 6, 0.1, cheap=True))
    assert torch.equal(b.sold, torch.where(b.outside(b.asked).any(1), 6, 0))

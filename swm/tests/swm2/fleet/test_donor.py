import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import donor as D  # noqa: E402


def follow(tape, readings, react):
    def who(x, h=None):
        return x[..., 2:3] * react + x[..., :1], h
    who.early = False
    w = tape.around(who)
    for f in readings:
        w(f)
        tape.moved.append(torch.ones(len(f)))
        tape.rates.append(tape.wrote[-1][..., 0])
    return tape


def test_readings_come_from_the_donor_and_the_schedule_stays_true():
    r = [torch.randn(6, 2, 4) for _ in range(3)]
    own = follow(D.Tape((0, 1), 3), r, 1.0)
    again, donor = follow(D.Tape((0, 1), 3, own.shown, 0), r, 1.0), follow(D.Tape((0, 1), 3, own.shown, 1), r, 1.0)
    assert all(torch.equal(a, b) for a, b in zip(own.wrote, again.wrote)) and all(torch.equal(a, b) for a, b in zip(own.shown, r))
    assert torch.equal(donor.shown[1][..., :2], r[1][..., :2]) and torch.equal(donor.shown[1][1, :, 2:], r[1][0, :, 2:]) and torch.equal(donor.shown[1][3, :, 2:], r[1][5, :, 2:])
    dark, donated = follow(D.Tape((0, 1), 3), r, 0.0), follow(D.Tape((0, 1), 3, own.shown, 1), r, 0.0)
    l = np.ones(3)
    assert all(D.identical(own, again, l, l).values()) and all(D.identical(dark, donated, l, l).values())
    assert min(D.change(own, donor, 2)[0]) > .1 and max(D.change(dark, donated, 2)[0]) == 0
    assert not D.identical(own, donor, l, l)["rules"] and not D.identical(own, again, l, l + .1)["losses"]
    donated.rates[1] = donated.rates[1] + 1e-6                                               # R000030/F76: another action with the same loss is a failure
    assert D.identical(dark, donated, l, l) == {"rules": True, "step sizes": False, "moves": True, "losses": True}


def test_credit_needs_donor_and_typical():
    r = np.random.default_rng(0)
    block = r.normal(.85, .02, 16)
    x = lambda s: block + s + r.normal(0, .003, (32, 1)) + r.normal(0, .003, (32, 16))
    much, little = [np.full(32, .4)] * 2, [np.full(32, .01), np.full(32, .4)]
    make = lambda donor, typical: {"own": x(0), "donor": x(donor), "typical": x(typical), "sightless": x(.026)}
    a = D.read(make(.016, 0), {"donor": much, "typical": much})                              # R000030/F76: donors harm, own readings bring nothing over typical ones
    assert a["own readings help"] == "NOT SHOWN" and a["donor"]["reading"] == "YES" and a["typical"]["reading"] == "NO" and abs(a["donor"]["remains (a number, no reason)"][0] - .01) < .003
    assert D.read(make(.016, .012), {"donor": much, "typical": much})["own readings help"] == "YES"
    assert D.read(make(.016, .012), {"donor": much, "typical": little})["own readings help"] == "NOT SHOWN"


def test_every_researcher_counts_once_in_the_reaction():
    """Batches of 6, 6, 6, 6, 6 and 2 researchers, only the last two react by 0.36: the mean over researchers is 0.0225 and not 0.06."""
    out = []
    for n, lr in ((6, 0.), (6, 0.), (6, 0.), (6, 0.), (6, 0.), (2, .36)):
        a, b = D.Tape((0,), 4), D.Tape((0,), 4)
        for t, v in ((a, 0.), (b, lr)):
            t.rates, t.moved = [torch.full((n * 4, 3), v)] * 2, [torch.full((n * 4,), float(np.exp(v)))] * 2
        out.append(D.change(a, b, n))
    m = [np.concatenate([o[k] for o in out]) for k in (0, 1)]
    assert [len(v) for v in m] == [32, 32] and all(abs(v.mean() - .0225) < 1e-5 for v in m)


def test_the_engine_is_asked_for_step_sizes_and_moves(monkeypatch):
    from swm2.fleet import engine as F
    monkeypatch.setattr(F, "advance", lambda tr, c, P, *a, **k: (P * 1.5, 0))
    usual, a, b = F.advance, D.Tape((0,), 2), D.Tape((0,), 2)
    for tape, lr in ((a, 0.0), (b, .3)):
        with D.moves(F, tape):
            F.advance(None, {"lr": torch.full((4, 3), lr)}, torch.ones(4, 5))
    assert F.advance is usual and torch.allclose(a.moved[0], torch.full((4,), .5)) and np.allclose(D.change(a, b, 2)[0], .3) and not D.change(a, b, 2)[1].any()


def test_typical_readings_are_the_mean_of_the_others():
    r = [torch.randn(6, 2, 4)]
    own = follow(D.Tape((0, 1), 3), r, 1.0)
    m = follow(D.Tape((0, 1), 3, own.shown, "mean"), r, 1.0).shown[0]
    assert torch.allclose(m[0, :, 2:], r[0][1:3, :, 2:].mean(0)) and torch.allclose(m[4, :, 2:], r[0][[3, 5], :, 2:].mean(0)) and torch.equal(m[..., :2], r[0][..., :2])


@pytest.mark.parametrize("shift", (1, "mean"))
def test_nothing_crosses_from_one_block_of_problems_to_another(shift):
    """R000031/F76: other networks in one block change what is shown in that block and nowhere else."""
    k = torch.randn(2 * 64, 3, 5)
    a = D.Tape((), 64, [k], shift, 16).see(torch.zeros_like(k))
    for block in (0, 7, 15):
        x = k.clone()
        x[torch.arange(128) % 16 == block] += 1
        hit = (D.Tape((), 64, [x], shift, 16).see(torch.zeros_like(k)) != a).any(-1).any(-1).nonzero().flatten()
        assert set((hit % 16).tolist()) == {block} and len(hit) == 8
    b = D.Tape((), 64, [k], shift, 1).see(torch.zeros_like(k))                               # the first run's way: it does cross
    x = k.clone()
    x[torch.arange(128) % 16 == 3] += 1
    assert set(((D.Tape((), 64, [x], shift, 1).see(torch.zeros_like(k)) != b).any(-1).any(-1).nonzero().flatten() % 16).tolist()) != {3}
    with pytest.raises(ValueError):
        D.Tape((), 16, [k], shift, 16)


def test_only_a_destroyed_network_may_have_other_rules():
    n = float("nan")
    p, q = torch.tensor([1., n, 3.]), torch.tensor([1., 2., 3.])
    assert D.alike(p, p.clone()) and not D.alike(p, q) and D.alike(p, q, True) and not D.alike(q, p, True) and not D.alike(p, torch.tensor([1., 2., 4.]), True)
    a = D.Tape((0,), 3)
    a.moved = [torch.tensor([1., 1., 1.]), torch.tensor([1., n, 1.]), torch.tensor([1., n, 1.])]
    assert D.destroyed(a) == 1


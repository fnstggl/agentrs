import os
import sys

import numpy as np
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
    assert D.faithful(own, again, l, l, l, l) == {"own readings again": True, "donors for the sightless": True}
    assert D.change(own, donor)[0] > .1 and D.change(dark, donated)[0] == 0
    assert not D.faithful(own, donor, l, l, l, l)["own readings again"] and not D.faithful(own, again, l, l, l, l + .1)["donors for the sightless"]


def test_caution_and_feedback_are_told_apart():
    """The review's example: 0.030 of the lead are smaller steps, or 0.010 are and 0.020 are feedback."""
    r = np.random.default_rng(0)
    block = r.normal(.85, .02, 16)
    x = lambda s: block + s + r.normal(0, .003, (32, 1)) + r.normal(0, .003, (32, 16))
    a = D.read({"own": x(0), "donor": x(0), "sightless": x(.03)}, (.4, .4))
    b = D.read({"own": x(0), "donor": x(.02), "sightless": x(.03)}, (.4, .4))
    c = D.read({"own": x(0), "donor": x(.02), "sightless": x(.03)}, (.01, .4))
    assert a["credited to seeing"] == "NOT SHOWN" and a["useful"]["reading"] == "NO" and a["other steps"]["reading"] == "YES"
    assert b["credited to seeing"] == "YES" and abs(b["other steps"]["gain"][0] - .01) < .003
    assert c["credited to seeing"] == "NOT SHOWN"


def test_the_engine_is_asked_for_step_sizes_and_moves(monkeypatch):
    from swm2.fleet import engine as F
    monkeypatch.setattr(F, "advance", lambda tr, c, P, *a, **k: (P * 1.5, 0))
    usual, a, b = F.advance, D.Tape((0,), 2), D.Tape((0,), 2)
    for tape, lr in ((a, 0.0), (b, .3)):
        with D.moves(F, tape):
            F.advance(None, {"lr": torch.full((4, 3), lr)}, torch.ones(4, 5))
    assert F.advance is usual and torch.allclose(a.moved[0], torch.full((4,), .5)) and abs(D.change(a, b)[0] - .3) < 1e-6 and D.change(a, b)[1] == 0


def test_typical_readings_are_the_mean_of_the_same_researchers_networks():
    r = [torch.randn(6, 2, 4)]
    own = follow(D.Tape((0, 1), 3), r, 1.0)
    m = follow(D.Tape((0, 1), 3, own.shown, "mean"), r, 1.0).shown[0]
    assert torch.allclose(m[:3, :, 2:], r[0][:3, :, 2:].mean(0, keepdim=True).expand(3, 2, 2)) and torch.equal(m[..., :2], r[0][..., :2]) and not torch.allclose(m[0, :, 2:], m[3, :, 2:])

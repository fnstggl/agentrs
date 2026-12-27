import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import factorial as X  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402
from swm2.fleet import pool as PO  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

RULES = [(f, a, b) for f in X.STEPS for a in X.GRADIENT for b in X.DECAY]


def world(neither, gradient, decay, both, writer, seed=0):
    """Losses of the four cells and of the writers, with noise every arm shares and noise of its own."""
    r = np.random.default_rng(seed)
    base = r.normal(0, 0.05, 384)
    at = {"neither": neither, "gradient": gradient, "decay": decay, "both": both}
    pick = {w: {k: i for i, k in enumerate(at)} for w in ("own step", "same step", "same movement")}
    return X.read(pick, {i: v + base + r.normal(0, 0.002, 384) for i, v in enumerate(at.values())}, {"w": writer + base + r.normal(0, 0.002, (32, 384))})["w"]["own step"]


def test_the_case_of_the_review_decay_that_does_nothing_beside_the_gradient_earns_nothing():
    """R000018/F54: base and decay alone 0.840, gradient alone and both 0.825, writers 0.820."""
    r = world(0.840, 0.825, 0.840, 0.825, 0.820)
    assert r["decay"]["reading"] == "ADDS NOTHING SHOWN" and r["gradient"]["reading"] == "EARNS HALF THE LEAD" and r["both together"]["reading"] == "EARNS HALF THE LEAD"


def test_other_worlds_are_told_apart():
    r = world(0.840, 0.840, 0.825, 0.825, 0.820)
    assert r["decay"]["reading"] == "EARNS HALF THE LEAD" and r["gradient"]["reading"] == "ADDS NOTHING SHOWN"
    r = world(0.840, 0.836, 0.836, 0.832, 0.810)
    assert r["decay"]["reading"] == r["gradient"]["reading"] == r["both together"]["reading"] == "ADDS SOMETHING"
    r = world(0.840, 0.840, 0.840, 0.820, 0.810)                                             # only together: neither may claim it
    assert r["decay"]["reading"] == r["gradient"]["reading"] == "ADDS NOTHING SHOWN" and r["both together"]["reading"] == "EARNS HALF THE LEAD" and r["more together than one by one"][1] > 0


def test_cells_are_compared_at_the_same_step_the_same_movement_and_their_own_step():
    loss = lambda f, a, b: 0.84 - 0.01 * (a == 0.6) - 0.01 * (b == 0.4) + 0.01 * abs(np.log(f * (1 + a)))
    strengths, pick, movement = X.choose(RULES, [loss(*r) for r in RULES], [f * (1 + a) for f, a, _ in RULES])
    assert (strengths["gradient"], strengths["decay"]) == (0.6, 0.4)
    who = {w: {k: RULES[i] for k, i in p.items()} for w, p in pick.items()}
    assert all((x[1] > 0, x[2] > 0) == (k in ("gradient", "both"), k in ("decay", "both")) for p in who.values() for k, x in p.items())
    assert len({x[0] for x in who["same step"].values()}) == 1 and who["own step"]["neither"][0] == 1.0 and who["own step"]["gradient"][0] == 0.55
    assert who["same movement"]["gradient"][0] == 0.55 and all(abs(np.log(x)) < 0.2 for x in movement["same movement"].values()) and movement["same step"]["gradient"] / movement["same step"]["neither"] == pytest.approx(1.6, abs=0.01)


def test_arms_on_other_draws_are_refused():
    a = {8: ["p", "q"]}
    X.same_draws(a, {8: ["p", "q"]})
    for other in ({8: ["q", "p"]}, {4: ["p", "q"]}, {8: ["p", "q"], 4: ["r"]}):
        with pytest.raises(RuntimeError):
            X.same_draws(a, other)
    x = lambda d: (np.zeros((8, 4)), d, np.zeros(8))
    with pytest.raises(RuntimeError):
        X.together([x(["p"]), x(["q"])])


def test_draws_are_recorded_as_they_are_used_and_movement_is_that_of_the_networks():
    """The digest follows problems and minibatches, not the arm; a rule with half the step moves about half as far."""
    pool, cond = PO.Pool("practice", "cpu", torch.float32), (dict(F.FAMILY["short"]), [(2, 32)])
    who = lambda *lr: F.fixed(torch.stack([R.inverse(lr=x, wd=1e-4) for x in lr]).to(torch.float32))
    l, d, m = X.judged(who(1e-3, 5e-4), 2, cond, pool, "t", b=4)
    l2, d2, _ = X.judged(who(3e-3, 1e-2), 2, cond, pool, "t", b=4)
    _, d3, _ = X.judged(who(1e-3, 5e-4), 2, cond, pool, "u", b=4)
    assert l.shape == (2, 4) and d == d2 != d3 and not np.allclose(l, l2) and 0.4 < m[1] / m[0] < 0.65

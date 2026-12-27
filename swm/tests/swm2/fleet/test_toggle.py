import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import toggle as G  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402
from swm2.fleet import pool as PO  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

COND = (dict(F.FAMILY["wide"], hidden=(3, 9)), [(2, 32), (1, 24)])
Z = R.inverse(lr=5e-3, wd=1e-4).to(torch.float32)
RULE = lambda b: torch.cat([Z, torch.tensor([0.0, b, 0.0])])


def pool():
    return PO.Pool("practice", "cpu", torch.float32)


def test_strength_zero_is_the_plain_rule_and_equal_arms_tie():
    p = pool()
    a, b, c = (G.judged(r, COND, p, "t", b=8) for r in (Z, RULE(0.0), RULE(0.0)))
    assert np.array_equal(a[0], b[0]) and np.array_equal(b[0], c[0]) and a[2] == b[2]
    assert not np.array_equal(G.judged(RULE(0.05), COND, p, "t", b=8)[0], a[0])
    r = G.needs(np.tile(a[0], 4), np.tile(a[0], 4), np.tile(a[0], 4), {"valid": True})
    assert r["decay over none"] == [0, 0, 0] and not r["decay helps at a fixed step"] and r["reading"] == "OPEN"


def test_only_numbers_that_can_act_are_counted():
    """A number is acting exactly if changing it can change the loss: compared with the gradient."""
    p, seen = pool(), []
    usual = F.research

    def look(who, tr, *a, **k):
        m = G.acting(tr)
        P = tr.init(1) + 0.3 * torch.randn(tr.G, tr.layout.N)
        g = sum(tr.grad(P + 0.1 * torch.randn_like(P), t, False)[1].abs() for t in range(24)) > 0
        assert not (g & ~m).any()                                                            # nothing that has a gradient is left out
        seen.append(float((g & m).sum() / m.sum()))
        assert m.float().mean() < 0.95
        return usual(who, tr, *a, **k)
    F.research = look
    try:
        G.judged(Z, COND, p, "t", b=8)
    finally:
        F.research = usual
    assert len(seen) == 2 and min(seen) > 0.9                                                # and nearly everything that is counted has one


def test_held_and_same_state_meet_the_way_exactly():
    p = pool()
    off, on = G.judged(RULE(0.0), COND, p, "t", b=8), G.judged(RULE(0.4), COND, p, "t", b=8)
    both = G.judged(RULE(0.4), COND, p, "t", b=8, wanted=off[1], state=off[1])
    same = G.judged(RULE(0.4), COND, p, "t", b=8, state=off[1])
    fit = G.matching(both[1], off[1])
    assert fit["valid"] and abs(fit["way to the kept state, realised / wanted"] - 1) < 1e-3 and not G.matching(on[1], off[1])["valid"]
    assert all(torch.equal(a["chosen"], b["chosen"]) for x in (both, same) for a, b in zip(x[1], off[1]))
    assert np.array_equal(G.judged(RULE(0.0), COND, p, "t", b=8, state=off[1])[0], off[0])   # its own choice, forced, changes nothing
    assert np.allclose(G.judged(RULE(0.0), COND, p, "t", b=8, wanted=off[1])[0], off[0], atol=1e-5)


def test_readings():
    r = np.random.default_rng(0)
    base = r.normal(0, .05, 1536)
    f = lambda off, on, held, valid=True, noise=.002: G.needs(*(v + base + r.normal(0, noise, 1536) for v in (off, on, held)), {"valid": valid})["reading"]
    assert f(.84, .83, .831) == "DOES NOT NEED LONGER MOVEMENT" and f(.84, .83, .84) == "NEEDS IT" and f(.84, .83, .84, noise=.2) == "OPEN" and f(.84, .83, .83, valid=False).startswith("NOT READ")

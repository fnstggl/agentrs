import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import movement as M  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402
from swm2.fleet import pool as PO  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

GOOD = {"valid": True}


def world(neither, both, held, pushed=0.84, fit=GOOD, noise=0.002):
    r = np.random.default_rng(0)
    base = r.normal(0, 0.05, 1536)
    x = dict(neither=neither, gradient=neither, decay=neither - 0.004, both=both, held=held, pushed=pushed)
    return M.read({k: v + base + r.normal(0, noise, 1536) for k, v in x.items()}, {"held": fit, "pushed": fit})


def test_the_readings():
    assert world(0.84, 0.83, 0.84)["needs the movement"] == "THE GAIN NEEDS THE MOVEMENT"
    assert world(0.84, 0.83, 0.831)["needs the movement"] == "THE GAIN DOES NOT NEED IT"
    assert world(0.84, 0.83, 0.835, noise=0.004)["needs the movement"] == "OPEN"
    assert world(0.84, 0.83, 0.84, noise=0.2)["needs the movement"] == "OPEN"                # a wide interval around no gain proves nothing (the mistake of G26)
    r = world(0.84, 0.83, 0.84, pushed=0.83, fit={"valid": False})
    assert r["needs the movement"].startswith("NOT READ") and r["movement alone"].startswith("NOT READ")
    r = world(0.84, 0.83, 0.84, pushed=0.83)
    assert r["movement alone"] == "HELPS" and r["single terms at their own best"] == {"gradient": "NOT SHOWN TO HELP ALONE", "decay": "HELPS ALONE"}


def test_every_cell_has_its_own_best_rule():
    d = {"rules": [[1, 0, 0], [2, 0, 0], [1, .3, 0], [1, .6, 0], [1, 0, .1], [1, .3, .1]], "near": [.9, .8, .7, .6, .5, .4]}
    assert M.cells(d) == {"neither": 1, "gradient": 3, "decay": 4, "both": 5}


def test_lengths_are_met_update_by_update_for_every_network_and_a_shift_is_noticed():
    pool, cond = PO.Pool("practice", "cpu", torch.float32), (dict(F.FAMILY["short"]), [(2, 32), (1, 24)])
    rule = lambda lr, a, b: torch.cat([R.inverse(lr=lr, wd=1e-4).to(torch.float32), torch.tensor([a, b, 0.0])])
    l, want, d = M.judged(rule(1e-3, 0.0, 0.0), cond, pool, "t", b=4)
    l2, free, d2 = M.judged(rule(3e-3, 0.3, 0.1), cond, pool, "t", b=4)
    l3, held, d3 = M.judged(rule(3e-3, 0.3, 0.1), cond, pool, "t", b=4, wanted=want)
    assert d == d2 == d3 and not np.allclose(l2, l3) and not np.allclose(l, l3)
    assert all(torch.allclose(a["moved"], b["moved"], rtol=1e-3) for a, b in zip(held, want))
    assert M.matching(held, want)["mean |log(realised / wanted)|"] < 1e-3 and not M.matching(free, want)["valid"]
    assert np.allclose(M.judged(rule(1e-3, 0.0, 0.0), cond, pool, "t", b=4, wanted=want)[0], l, atol=1e-5)      # its own lengths change nothing
    whole, kept = M.way(want)
    assert whole.shape == (8,) and (kept <= whole + 1e-9).all() and np.allclose(whole[:4], want[0]["moved"].sum(0).numpy(), rtol=1e-5)


def test_without_a_chosen_state_the_whole_way_is_matched():
    pool, cond = PO.Pool("practice", "cpu", torch.float32), (dict(F.FAMILY["short"]), [(2, 32), (1, 24)])
    rule = lambda lr, a, b: torch.cat([R.inverse(lr=lr, wd=1e-4).to(torch.float32), torch.tensor([a, b, 0.0])])
    _, want, d = M.judged(rule(1e-3, 0.0, 0.0), cond, pool, "t", b=4, keep=0.0)
    _, held, d2 = M.judged(rule(3e-3, 0.3, 0.1), cond, pool, "t", b=4, wanted=want, keep=0.0)
    whole, kept = M.way(held)
    fit = M.matching(held, want)
    assert d == d2 and np.allclose(whole, kept) and fit["valid"] and abs(fit["way to the kept state, realised / wanted"] - 1) < 1e-3


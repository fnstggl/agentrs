"""The independent check of a live path must catch a hidden label, a graph changed alone and a worth that is not the one it stopped by"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import livepath as LP                                                                        # noqa: E402


def made(P=4):
    r = np.random.default_rng(0)
    fixed = r.uniform(.01, .2, (P, 2, 3))
    fixed[:, 1, 0] = fixed[:, 0, 0]                                                          # nothing told yet: twins are alike
    price, z = .05, {}
    fixed[:, :, 0] = np.maximum(fixed[:, :, 0], .06)
    n = np.where(fixed[..., 1] < price, 1, np.where(fixed[..., 2] < price, 2, 3))
    out = np.arange(64)[None, None] < 8 * n[..., None]
    f = r.dirichlet(np.ones(4), (P, 2, 256))
    worth = np.where(np.arange(3) <= n[..., None], fixed, np.nan)
    for a in ("live", "live, poisoned", "live, own signal"):
        z |= {f"arm:{a}": f, f"released:{a}": out, f"fitted:{a}": out, f"used:{a}": out, f"budget:{a}": 32, f"worth:{a}": worth, f"bought:{a}": 8 * n}
    z |= {f"gain:maker own@{m}": fixed[..., j] for j, m in enumerate((8, 16, 24))}
    g = {f"graph:{a}": r.normal(size=(1, 1, 50)).repeat(P, 0).repeat(2, 1) for a in ("live",)}
    g |= {f"graph:{a}": g["graph:live"].copy() for a in ("live, poisoned", "live, own signal")}
    return z, g


def test_an_honest_path_passes_and_three_planted_faults_do_not():
    z, g = made()
    r = LP.checks(z, g)
    key = "worth of the live run against the fixed run at every decision reached"
    assert r["arms, and arms refused"] == [3, []] and all(v["same"] for v in r["same artifact"].values()) and r[key]["largest difference"] == 0 and r["first worth alike in the twins"] == 0
    assert all(q[2] for q in LP.rule(z))
    g["graph:live, poisoned"][1, 0, 7] += 1
    assert not LP.checks(z, g)["same artifact"]["live, poisoned = live"]["same"]
    hidden = z["released:live"].copy()
    hidden[0, 0, 63] = True
    assert LP.checks({**z, "released:live": hidden}, g)["arms, and arms refused"][1] == ["live"]
    w = z["worth:live"].copy()
    w[2, 1, 0] += .01
    bad = LP.checks({**z, "worth:live": w}, g)
    assert bad[key]["largest difference"] > .009 and bad["first worth alike in the twins"] > .009

"""Twins of a new composition: equal in all that is open, apart in replies only, and the judge finds planted differences on the right kind"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import nested as NJ                                                                          # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import nested as NE, population as PO, roles as RO                           # noqa: E402

A = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


def test_twins_and_judge():
    f = list(PO.draw("nested test", 18)[0].values())
    F, G = [tuple(f[2 * h:2 * h + 2]) for h in range(6)], f[6:]
    W = [{b: [(str(j), np.asarray(o(*A), np.float32)) for j, o in enumerate(q)] for b in NE.BANKS[:2]} for q in F]
    pub, rep, prv = NE.pack("s", F, W, G[:12], [((h + 2) % 6, (h + 1) % 6) for h in range(6)], 2, E.HELD_FAM)
    n = 6 * 2 * 2
    assert pub["lots"].shape == (n, 64, E.D) and rep["replies"].shape == (n, 2, 64) and prv["yq"].shape == (n, 2, 256) and pub["banks"].shape[:3] == (6, 3, 4)
    assert not {"unseen", "place", "node", "yq", "inner", "replies"} & set(pub)
    away = prv["away"]
    same = prv["yq"][:, 0] == prv["yq"][:, 1]
    assert all(same[i][~away[i]].all() and not same[i][away[i]].all() for i in range(n)) and (rep["replies"][:, 0] != rep["replies"][:, 1]).mean() > .15
    assert set(prv["unseen"][:, 0]) == {0, 1}                                                # which twin comes first says nothing
    again = NE.pack("s", F, W, G[:12], [((h + 2) % 6, (h + 1) % 6) for h in range(6)], 2, E.HELD_FAM)
    assert all(np.array_equal(pub[q], again[0][q]) for q in pub)
    back = NE.opened(NE.compact(pub))
    assert set(back) == set(pub) and all(np.abs(back[q] - pub[q]).max() <= 2e-3 * np.abs(pub[q]).max() for q in ("donor_X", "first", "lots", "asked"))
    un = prv["unseen"] == 1
    def arm(shared, unseen):
        w = np.where(un, unseen, shared)[:, :, None, None]
        return w * np.eye(4)[prv["yq"]] + (1 - w) / 4
    r = NJ.judge(pub, prv, {"arm:memory": arm(.6, .3), "arm:scratch": arm(.4, .3)}, ["memory:OVER:scratch"])
    assert r["shared"]["memory over scratch"][1] > .1 and abs(r["unseen"]["memory over scratch"][0]) < 1e-9

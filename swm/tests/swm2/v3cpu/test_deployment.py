"""The pack of the shared deployment test: lived operations only in the recurring twins, nothing secret in the open files, the judge tells recurring, novel and strange apart by history"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import deployment as DE                                                                      # noqa: E402
from swm2.v3cpu import born as BO, fast as FA, lives as LI, nested as NE, swap              # noqa: E402

A = DE.KE.A


def exact(folder, n):
    for h in range(n):
        F = DE.lived("pack test", n, h)
        np.savez(folder / f"life.{h}.npz", **{f"after {m}|{8 - c}|{c}": np.asarray(f(*A), np.float32) for m in (4, 16) for c, f in enumerate(F)}, facts=np.array("{}"))


def test_pack_and_judge(tmp_path):
    n = 3
    exact(tmp_path, n)
    past, pub, rep, prv = DE.pack("pack test", n, str(tmp_path), 1, past=20)
    P = n * 3
    assert past["past_y"].shape == (n, 20, 24) and past["mixed_y"].shape == (20, 24) and not any("asked" in q or q.startswith("new") for q in past)
    assert pub["lots"].shape == (P, 64, DE.E.D) and rep["replies"].shape == (P, 2, 64) and pub["banks"].shape[:3] == (n, 3, 4) and prv["part"].sum() == n
    assert not {"unseen", "place", "node", "yq", "inner", "part", "replies", "salt", "kinds"} & (set(pub) | set(past))
    open_ = json.dumps({q: v.tolist() for q, v in pub.items() if v.ndim < 2})
    assert "pack test" not in open_
    # the lived operation explains the quantity of the recurring twin and of no other: the first two most used words are the donor's own
    w = [lambda a, b, t=pub["banks"][0, 1, c]: swap.read(t.astype(np.float32), a, b) for c in range(2)]
    a, b = np.random.default_rng(0).normal(size=(2, 500))
    F = DE.lived("pack test", n, 0)
    assert all(np.corrcoef(w[c](a, b), F[c](a, b))[0, 1] > .98 for c in range(2))
    un, own = prv["unseen"] == 1, prv["part"][:, None] == 0

    def arm(recurring, novel, strange):
        q = np.where(own, np.where(un, novel, recurring), strange)[:, :, None, None]
        return q * np.eye(4)[prv["yq"]] + (1 - q) / 4
    r = DE.judge(pub, prv, {"arm:memory": arm(.6, .4, .2), "arm:scratch": arm(.4, .4, .3), "cost:memory": np.where(own, 24, 40) * np.ones((P, 2))}, ["memory:OVER:scratch"])
    m, g = arm(.6, .4, .2), np.arange(P * 2 * 5).reshape(P, 2, 5)
    h = g.copy()
    h[0, 1, 3] += 1                                                                          # one place of one graph is another one: seen, and named
    s = DE.judge(pub, prv, {"arm:truth": m, "arm:restored": m, "arm:other": m, "graph:truth": g, "graph:restored": g, "graph:other": h}, ["restored:SAME:truth", "other:SAME:truth"])["same"]
    assert s["restored and truth"] == {"graphs alike in every field": 1., "fields that ever differ": [], "largest difference of a forecast": 0.}
    assert s["other and truth"]["graphs alike in every field"] < 1 and s["other and truth"]["fields that ever differ"] == [3]
    d = {g: r[g]["memory over scratch"] for g in ("recurring", "novel", "strange")}
    assert d["recurring"][1] > .1 and abs(d["novel"][0]) < 1e-9 and d["strange"][2] < 0 and r["costs"]["recurring"]["memory"] == 24 and r["costs"]["strange"]["memory"] == 40


def test_a_life_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(DE, "N", 2), monkeypatch.setattr(DE, "LOOKS", (1, 2))
    real = BO.birth
    monkeypatch.setattr(BO, "birth", lambda X, y, k, seed: real(X, y, k, seed, places=1, first=2, then=2, again=0))
    before = set(LI.UNKNOWN)
    DE.live("pack test", 3, str(tmp_path), 0, steps=2)
    z = np.load(tmp_path / "life.0.npz")
    assert set(LI.UNKNOWN) == before and any(q.startswith("after 2|") for q in z.files) and FA is not None and NE.BANKS[1] == "after 16"

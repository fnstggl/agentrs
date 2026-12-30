"""BOOK1: nothing private in the open file, the learner answers from the open file alone, wrong answers are refused"""
import importlib
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
from swm2.v3cpu import book as BK, formulas as FM                                             # noqa: E402

C = importlib.import_module("formulas_packet")


def test_packet_answer_and_judge(tmp_path, monkeypatch):
    monkeypatch.setattr(FM, "F", {n: FM.F[n] for n in ("I.12.1", "I.14.3", "II.15.4", "II.34.2")})
    pub, prv = C.draw("test")
    assert set(pub) == {"past_X", "past_y", "past_d", "past_k", "new_X", "new_y", "new_d", "new_k", "labels"}          # no names, no order, no asked label, no place
    assert pub["new_y"].shape == (6, 128) and pub["new_X"].shape == (6, 512, 14) and prv["met"].sum() == 2
    assert all(v.dtype != object for v in pub.values())
    monkeypatch.setattr(BK.VA, "find", lambda X, y, k, f=BK.VA.fit: (f(X[:, :2], y, k, steps=60)[0], [0, 1], 0.))
    monkeypatch.setattr(BK, "ordinary", lambda U, y, k, n, A: np.full((BK.PARTS, len(A), k), 1 / k))
    C.answer(pub, str(tmp_path / "me.npz"))
    r = C.judge(pub, prv, [str(tmp_path / "me.npz")])
    assert r["new formulas (volumes II and III)"]["units"] == 2 and "new families only (volumes II and III, no ordering of volume I)" not in r and "me/own over me/conventional" in r["formulas lived once (volume I)"]["over"]
    z = dict(np.load(tmp_path / "me.npz"))
    assert np.array_equal(z["one:own"], z["one:own, restored"]) and not np.array_equal(z["one:own"], z["one:own, cut"]) and (z["work:own"] > 0).all()
    assert {"me/own over me/alien", "me/own over me/person", "me/own over me/own, cut"} <= set(r["new formulas (volumes II and III)"]["one graph"]["over"])
    forged = z["one:own, restored"].copy()
    forged[0, 0, 0] = np.roll(forged[0, 0, 0], 1) if len(set(forged[0, 0, 0].tolist())) > 1 else forged[0, 0, 1]
    np.savez(tmp_path / "forged.npz", **{**z, "one:own, restored": forged})
    with pytest.raises(ValueError):
        C.judge(pub, prv, [str(tmp_path / "forged.npz")])
    later = {**pub, "new_y": pub["new_y"].copy()}
    later["new_y"][:, 32:] = 0                                                                  # labels after the 32nd changed: the first three answers stay
    C.answer(later, str(tmp_path / "two.npz"))
    a, b = np.load(tmp_path / "me.npz")["arm:own"], np.load(tmp_path / "two.npz")["arm:own"]
    assert np.allclose(a[:, :3], b[:, :3]) and not np.allclose(a[:, 4], b[:, 4])
    assert np.array_equal(z["one:own"], np.load(tmp_path / "two.npz")["one:own"])
    bad = a.copy()
    bad[0, 0, 0] *= 2
    np.savez(tmp_path / "bad.npz", **{"arm:own": bad})
    with pytest.raises(ValueError):
        C.judge(pub, prv, [str(tmp_path / "bad.npz")])


def test_a_gain_on_old_orderings_alone_earns_nothing_on_new_families(tmp_path):
    """The control of review R000098 (F147): an arm better by .10 on the formulas that are old orderings under new names and equal elsewhere"""
    fam = FM.families()
    old = {n for n in FM.F if not n.startswith("I.") and fam[n].startswith("I.")}
    assert {"II.34.2", "II.34.11", "II.38.3", "II.4.23"} <= old and fam["II.34.11"] == fam["II.38.3"] == fam["I.34.8"] and fam["II.4.23"] == fam["I.39.11"]
    r = np.random.default_rng(0)
    name = np.array([n for n in FM.F if not n.startswith("I.") for _ in range(2)] + [n for n in FM.F if n.startswith("I.")])
    y = r.integers(0, 3, (len(name), 256))
    pub, prv = {"new_k": np.full(len(name), 3)}, {"asked_y": y, "formula": name, "met": np.array([n.startswith("I.") for n in name])}
    p = np.zeros((len(name), len(BK.AT), 256, 5))
    p[..., :3] = (1 - r.uniform(.4, .8, (len(name), 1, 1)))[..., None] / 2
    q = np.take_along_axis(1 - 2 * p[..., :1], np.zeros((1, 1, 1, 1), int), 3)
    np.put_along_axis(p, y[:, None, :, None].repeat(len(BK.AT), 1), q, 3)
    better = p.copy()
    for i, n in enumerate(name):
        if n in old:
            c = p[i, 0, 0, y[i, 0]] * np.exp(.1)
            better[i, ..., :3] = (1 - c) / 2
            np.put_along_axis(better[i], y[i][None, :, None].repeat(len(BK.AT), 0), c, 2)
    np.savez(tmp_path / "a.npz", **{"arm:conventional": p, "arm:own": better})
    o = {g: v["over"]["a/own over a/conventional"]["32"] for g, v in C.judge(pub, prv, [str(tmp_path / "a.npz")]).items()}
    assert np.allclose(o["new families only (volumes II and III, no ordering of volume I)"], 0) and np.allclose(o["formulas lived once (volume I)"], 0)
    assert np.isclose(o["old orderings under new names"][0], .1, atol=1e-3) and o["new formulas (volumes II and III)"][0] > .01

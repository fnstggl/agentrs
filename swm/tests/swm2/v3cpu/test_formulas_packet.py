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
    monkeypatch.setattr(FM, "F", {n: FM.F[n] for n in ("I.12.1", "I.14.3", "II.15.4")})
    pub, prv = C.draw("test")
    assert set(pub) == {"past_X", "past_y", "past_d", "past_k", "new_X", "new_y", "new_d", "new_k", "labels"}          # no names, no order, no asked label, no place
    assert pub["new_y"].shape == (4, 128) and pub["new_X"].shape == (4, 512, 14) and prv["met"].sum() == 2
    assert all(v.dtype != object for v in pub.values())
    monkeypatch.setattr(BK.VA, "find", lambda X, y, k, f=BK.VA.fit: (f(X[:, :2], y, k, steps=60)[0], [0, 1], 0.))
    monkeypatch.setattr(BK, "ordinary", lambda U, y, k, n, A: np.full((BK.PARTS, len(A), k), 1 / k))
    C.answer(pub, str(tmp_path / "me.npz"))
    r = C.judge(pub, prv, [str(tmp_path / "me.npz")])
    assert r["new formulas (volumes II and III)"]["formulas"] == 1 and "me/own over me/conventional" in r["formulas lived once (volume I)"]["over"]
    later = {**pub, "new_y": pub["new_y"].copy()}
    later["new_y"][:, 32:] = 0                                                                  # labels after the 32nd changed: the first three answers stay
    C.answer(later, str(tmp_path / "two.npz"))
    a, b = np.load(tmp_path / "me.npz")["arm:own"], np.load(tmp_path / "two.npz")["arm:own"]
    assert np.allclose(a[:, :3], b[:, :3]) and not np.allclose(a[:, 4], b[:, 4])
    bad = a.copy()
    bad[0, 0, 0] *= 2
    np.savez(tmp_path / "bad.npz", **{"arm:own": bad})
    with pytest.raises(ValueError):
        C.judge(pub, prv, [str(tmp_path / "bad.npz")])

"""A tiny life with unmarked kinds from end to end: problems of the life and new ones never share an operation, learning is keyed, all arms answer, the reader keeps the two parts apart"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import troupes as TS                                                                         # noqa: E402


def test_life_and_tests(tmp_path, monkeypatch):
    monkeypatch.setattr(TS, "KINDS", 2), monkeypatch.setattr(TS, "EACH", 2), monkeypatch.setattr(TS, "NEW", 1), monkeypatch.setattr(TS, "AT", (64, 128))
    monkeypatch.setattr(TS, "TEACH", dict(steps=3, batch=2, codes=8, blur=.4, hold=1., most=.3))
    monkeypatch.setattr(TS, "of", lambda salt, lives, s, far=False: [4 * s + 2 * far, 4 * s + 2 * far + 1])
    o = TS.stream("tiny", 2, 0)
    assert sorted(o) == [(0, 0), (0, 1), (1, 0), (1, 1)] and o == TS.stream("tiny", 2, 0) and {k for k, _ in TS.stream("tiny", 2, 1)} == {4, 5}
    a, b = (TS.problem("tiny", 2, 0, part, 0, TS.E.TRAIN_FAM)[3](*TS.KE.A) for part in ("live", "test"))
    assert not np.allclose(a, b)                                                             # an operation of its own in every problem
    assert TS.near(a, a) > .999 and TS.near(a, -3 * a.T + 1) > .999
    for s in (0, 1):
        TS.live("tiny", 2, str(tmp_path), s)
    small = lambda q, Z, y, k, w, ask, real=TS.TR.birth, **kw: real(q, Z, y, k, w, ask, **{**kw, "codes": 8, "keep": 4, "moves": min(2, kw.get("moves", 2)), "speak": 2})
    monkeypatch.setattr(TS.TR, "birth", small)
    monkeypatch.setattr(TS.KN, "birth", lambda *a, real=TS.KN.birth, **kw: real(*a, **kw, draws=4, first=2, then=2, wide=2, go=1))
    monkeypatch.setattr(TS.KE.FO, "strong", lambda V, y, k, A: np.full((len(A), k), 1 / k))
    for s in (0, 1):
        TS.test("tiny", 2, str(tmp_path), s)
    r = TS.read(str(tmp_path))
    assert set(r["kinds of the life"]["loss"]) == {"true", "raw, strong", "own, all", "own, quarter", "foreign", "untaught", "recall", "bed of the same words"}
    assert r["kinds of the life"]["loss"]["true"]["128"] < r["kinds of the life"]["loss"]["raw, strong"]["128"]
    assert len(json.load(open(tmp_path / "test.0.json"))["tests"]) == 4 and r["lives"]["number"] == 2

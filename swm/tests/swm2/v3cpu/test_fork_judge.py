"""The judge carries out what was handed over: no change or lots, no credit; another change, other numbers; put back, the same numbers (R000073/F121). Changes decided here and replayed there agree"""
import os
import sys

import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import fork as FK, lives as LI, revise as RV, roles as RO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import fork as FO                                                                            # noqa: E402

A = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


@pytest.fixture(scope="module")
def packed():
    F = [{o: LI.UNKNOWN[o] for o in q} for q in (("length", "wave"), ("angle", "nearer"), ("length", "nearer"), ("angle", "wave"))]
    r = np.random.default_rng(0)
    words = [{s: {str(j): (f(*A) + r.normal(0, .05, A[0].shape)).astype(np.float32) for j, f in enumerate(q.values())} for s in FK.STATE.values()} for q in F]
    pub, host, prv = FK.pack("judge", 1, E.HELD_FAM, F, words, [{s: {m: 1 for m in w[s]} for s in w} for w in words])
    return FK.opened(FK.compact(pub)), host, prv


def test_no_credit_without_change_and_lots(tmp_path):
    ok = dict(change=np.zeros((2, 3, 4), int), lots=np.tile(np.arange(8).reshape(2, 4), (2, 3, 1, 1)), bank=np.array("new"))
    save = lambda **v: (np.savez(tmp_path / "s.npz", **v), str(tmp_path / "s.npz"))[1]
    assert FO.submitted(save(**ok), 2)[0] == "new"
    for q in ok:
        with pytest.raises(RV.Refused):
            FO.submitted(save(**{k: v for k, v in ok.items() if k != q}), 2)
    with pytest.raises(RV.Refused):
        FO.submitted(save(**{**ok, "lots": np.zeros((2, 3, 2, 4), int)}), 2)
    with pytest.raises(RV.Refused):
        FO.submitted(save(**ok, change_crossed=ok["change"]), 2)


def test_replay(packed):
    pub, host, prv = packed
    out, facts = FO.arms(pub, host, 0, banks=("new",))
    say = lambda i: facts[i]["new"]["open, worth"]
    change = np.zeros((4, 3, 4), int)
    lots = np.tile(np.arange(8).reshape(2, 4), (4, 3, 1, 1))
    for i in range(3):
        k, *v = say(i)["change"]
        change[0, i], lots[0, i] = (FO.KIND.index(k), *v), np.array(say(i)["lots"]).reshape(2, 4)
    play = lambda c: FO.replayed(pub, host, 0, "new", {"": (c, lots.reshape(4, 3, 8))})[0]
    one = play(change)
    for i in range(3):                                                                       # what my own arm decided is carried out to the same numbers by the judge
        for end in ("own 16", "own 32"):
            assert np.allclose(one[i][f"submitted: {end}"], out[i][f"new: open, worth: {end}"], atol=1e-9)
    other = change.copy()
    other[0, 0] = (1, 0, *[c for c in range(int(pub["d"][0])) if c not in pub["binding"][0]][:2])
    two = play(other)
    assert all(np.abs(two[0][q] - one[0][q]).max() > .01 for q in one[0]) and all(np.array_equal(two[1][q], one[1][q]) for q in one[1])
    back = play(change)
    assert all(np.array_equal(back[i][q], one[i][q]) for i in range(3) for q in one[i])
    with pytest.raises(RV.Refused):
        other[0, 0] = (1, 0, 0, 0)
        play(other)
    # confidence is not a change: the same edit under any shares gives the same executable
    assert "own 16" in " ".join(out[0]) and not any("shares: own" in q for q in out[0])
    # decisions and tables of two banks crossed (R000075/F123): the first-eight changes are read, not ignored, and keep on the same rows stands beside them
    live, first = {"": (change, lots.reshape(4, 3, 8))}, {"own": change, "crossed": np.zeros_like(change)}
    files = {("open", b): (live, first) for b in ("new", "replay")}
    x = FO.crossing(pub, host, 0, files)[0]
    assert np.array_equal(x[1]["open, new: own 16"], one[1]["submitted: own 16"])
    for i in range(3):
        assert np.array_equal(x[i]["first eight, open: new decides, new plays, crossed: own 32"], x[i]["first eight, new plays, keep: own 32"])
    moved = {**first, "own": np.where(np.arange(3)[None, :, None] == 0, np.array([1, 0, *[c for c in range(int(pub["d"][0])) if c not in pub["binding"][0]][:2]]), change)}
    z = FO.crossing(pub, host, 0, {q: (live, moved if q[1] == "new" else first) for q in files})[0]
    q = "first eight, open: {} decides, new plays, own: own 32"
    assert not np.array_equal(z[0][q.format("new")], x[0][q.format("new")]) and np.array_equal(z[0][q.format("replay")], x[0][q.format("replay")])

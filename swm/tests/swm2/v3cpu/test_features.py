"""F103: before a purchase the four look alike, change rates match, the same features stay the same, and with true tables split and edit each win where they should"""
import importlib.util
import os

import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import bank as BK, features as FE, revise as RV

HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("features_play", os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu", "features.py"))
PL = importlib.util.module_from_spec(s)
s.loader.exec_module(PL)


@pytest.fixture(scope="module")
def packet():
    names = np.repeat(BK.OPS, 2)
    T = np.stack([BK.true(o) for o in names])
    words = dict(names=names, kin=np.array([[3, 3, i % 2, 1] for i in range(8)]), tables=np.stack([T, T]))
    return FE.pack("test", 4, E.TRAIN_FAM, words, np.random.default_rng(0).normal(size=(8, 65, 65)).astype(np.float32))


def test_group(packet):
    pub, rep, prv = packet
    for g in range(4):
        X, kind = RV.inputs(pub["seed"][g], pub["d"][g], RV.DONOR + 2048), [FE.KINDS[j] for j in prv["kind"][g]]
        side, far = X[:, prv["column"][g]] * prv["side"][g], int(prv["telling"][g])
        assert (side[pub["first"][g]] < 0).all() and (side[pub["lots"][g, 1 - far]] < 0).all() and (side[pub["lots"][g, far]] > 0).all()
        assert np.array_equal(side[pub["asked"][g]] > 0, prv["away"][g]) and prv["away"][g].mean() == .5
        assert (rep["replies"][g, :, 1 - far] == rep["replies"][g, :1, 1 - far]).all()          # inside nobody differs
        base = prv["yq"][g, kind.index("holds")]
        d = {k: (prv["yq"][g, i] != base)[prv["away"][g]].mean() for i, k in enumerate(kind)}
        assert (prv["yq"][g][:, ~prv["away"][g]] == base[~prv["away"][g]]).all() and abs(prv["rate"][g, 0] - prv["rate"][g, 1]) <= .08
        assert min(d["new readout"], d["changed feature"], d["noise"]) > .08
        assert prv["idle"][g] != prv["node"][g] and len(set(pub["slots"][g])) == 6 and prv["column"][g] not in pub["slots"][g]


def test_hidden_slots(packet):
    names = np.repeat(BK.OPS, 2)
    T = np.stack([BK.true(o) for o in names])
    words = dict(names=names, kin=np.array([[3, 3, i % 2, 1] for i in range(8)]), tables=np.stack([T, T, T]))
    pub, rep, prv = FE.pack("test", 2, E.TRAIN_FAM, words, np.random.default_rng(0).normal(size=(8, 65, 65)).astype(np.float32), hide=True)
    assert "slots" not in pub and prv["slots"].shape == (2, 6) and pub["bank"].shape == (2, 3, BK.SIZE, 65, 65)
    assert np.array_equal(prv["slots"], packet[0]["slots"][:2]) and np.array_equal(rep["replies"], packet[1]["replies"][:2])


def test_arms_and_judge(packet, tmp_path):
    pub, rep, prv = packet
    f = [str(tmp_path / f"{i}.npz") for i in range(2)]
    PL.own(pub, rep, prv, f[0], 0, 2)
    PL.own(pub, rep, prv, f[1], 2, 4)
    z = PL.joined(f[::-1])
    assert z["logp"].shape == (len(PL.ARMS), 4, 4, RV.ASKED, 4) and np.allclose(np.exp(z["logp"]).sum(-1), 1, atol=1e-4)
    w = PL.lock(prv, z)
    o = PL.judged(prv, z, w)
    assert abs(sum(w["true"]) - 1) < 1e-3
    l = o["loss outside"]
    assert l["changed feature"]["true: edit"] < l["changed feature"]["true: shared"] and l["holds"]["true: shared"] < l["holds"]["true: split"]
    told = {k: "shared" if k in ("holds", "noise") else "split" if k == "new readout" else "edit" for k in FE.KINDS}
    assert all(l[k]["true: told kind"] == l[k][f"true: {a}"] for k, a in told.items())
    assert min(o["loss, all"][f"true: {a}"] for a in PL.FIXED) >= o["loss, all"]["true: blind"] - 1e-6

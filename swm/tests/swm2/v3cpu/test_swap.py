"""Hand-over of bodies: tables mean the same on both sides, the public part does not name anything, the judge finds what was put in."""
import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import lives as LI
from swm2.v3cpu import swap as SW


@pytest.fixture(scope="module")
def packed():
    H = [(o, s, {a: LI.UNKNOWN[o] if a != "other" else LI.UNKNOWN["wave" if o != "wave" else "length"] for a in SW.ARMS}) for o in ("length", "wave") for s in (1, 2, 3, 4)]
    return SW.pack(H, b"secret", 2, E.HELD_FAM, E.C, E._score)


def test_a_table_is_the_operation():
    r = np.random.default_rng(0)
    a, b = r.uniform(-4, 4, (2, 500))
    for n in ("length", "wave", "nearer"):
        assert np.abs(SW.read(SW.table(LI.UNKNOWN[n]), a, b) - LI.UNKNOWN[n](a, b)).mean() < 0.03                      # "nearer" jumps, the table cannot
    t = SW.table(LI.UNKNOWN["wave"])
    assert SW.read(t, 9.0, 0.5) == SW.read(t, 4.0, 0.5) and np.isclose(SW.read(t, -4.0, 4.0), t[0, -1])


def test_nothing_public_names_an_arm(packed):
    pub, prv = packed
    assert set(pub) == {"table", "parity_in", "parity_out", "seed", "d", "k", "y"} and pub["y"].shape[2] == SW.ROWS and prv["y"].shape[2] == SW.ASKED
    assert len({tuple(a) for a in prv["arm"]}) > 1 and list(prv["operation"]) != ["length"] * 4 + ["wave"] * 4
    h, c = 0, 1                                                                              # the labels follow from the rows of the seed and the operation of the history
    X = SW.inputs(pub["seed"][h, c], pub["d"][h, c])
    z = [LI.UNKNOWN[prv["operation"][h]](X[:SW.ROWS, a], X[:SW.ROWS, b]) for a, b in prv["pairs"][h, c]]
    k = int(pub["k"][h, c])
    cells = (np.digitize(z[0], np.quantile(z[0], [.25, .5, .75])) * 4 + np.digitize(z[1], np.quantile(z[1], [.25, .5, .75])))
    right = sum(np.bincount(pub["y"][h, c][cells == q], minlength=k).max() for q in range(16) if (cells == q).any()) / SW.ROWS
    assert right > np.bincount(pub["y"][h, c], minlength=k).max() / SW.ROWS + 0.1


def test_the_judge(packed):
    pub, prv = packed
    H, R, A, k = *prv["y"].shape[:2], len(SW.ARMS) + 1, int(pub["k"].max())
    p = np.zeros((H, R, A, len(SW.STATES), SW.ASKED, k))
    for h in range(H):
        for c in range(R):
            n = int(pub["k"][h, c])
            for a in range(A):
                arm = SW.ARMS[prv["arm"][h, a]] if a < A - 1 else "none"
                w = {"learned": .5, "true": .8}.get(arm, .2)
                p[h, c, a, :, :, :n] = (1 - w) / n
                p[h, c, a, :, np.arange(SW.ASKED), prv["y"][h, c]] += w
                if arm == "learned":                                                         # here the state is worth something beside the rows
                    i = SW.STATES.index("new")
                    p[h, c, a, i] *= .5
                    p[h, c, a, i, np.arange(SW.ASKED), prv["y"][h, c]] += .5
    with np.errstate(divide="ignore"):
        o = SW.judge(pub, prv, {"logp": np.log(p)})
        assert o["over"]["learned over random"]["new"][1] > 0 and o["over"]["true over learned"]["new"][1] > 0 and o["over"]["random, again over random"]["8"] == [0, 0, 0]
        s = o["what the state is worth (paired in every arm)"]
        assert s["new over reset"]["learned"][1] > 0 and s["new over reset"]["random"] == [0, 0, 0] and s["new over replay"]["learned"][1] > 0 and o["decisions"] == {}
        w = np.zeros(p.shape[:4], int)
        w[:, :, :, SW.STATES.index("new")] = 1
        assert set(SW.judge(pub, prv, {"logp": np.log(p), "decision": w})["decisions"]["first paid action differs, new and reset"].values()) == {1.0}
        with pytest.raises(ValueError):
            SW.judge(pub, prv, {"logp": np.log(p * 0.9)})
        with pytest.raises(ValueError):
            SW.judge(pub, prv, {"logp": np.log(p)[:, :, 1:]})

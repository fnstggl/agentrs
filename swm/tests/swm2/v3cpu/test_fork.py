"""Twins are the same up to their replies, the open part holds nothing of the judge's, the permutation keeps labels, words keep their places"""
import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import fork as FK, lives as LI, roles as RO

A = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


@pytest.fixture(scope="module")
def packed():
    F = [{o: LI.UNKNOWN[o] for o in q} for q in (("length", "wave"), ("angle", "nearer"), ("length", "nearer"), ("angle", "wave"))]
    r = np.random.default_rng(0)
    T = lambda f, s: (f(*A) + r.normal(0, s)).astype(np.float32)
    words = [{s: {str(j + 10 * i): T(f, .01) for i in range(1 if s == "after 4" else 2) for j, f in enumerate(q.values())} for s in FK.STATE.values()} for q in F]
    use = [{s: {m: 9 - int(m) % 10 for m in w[s]} for s in w} for w in words]
    return FK.pack("test", 3, E.HELD_FAM, F, words, use), F, words


def test_twins(packed):
    (pub, host, prv), F, words = packed
    assert len(pub["k"]) == 12 and not {"kind", "yq", "node", "column", "on_menu", "other", "zero", "shuffle", "replies", "menu", "ops"} & set(pub)
    s = np.argsort(prv["kind"], 1)
    y = np.take_along_axis(prv["yq"], s[..., None], 1)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert (y[:, a] == y[:, b])[~pub["away"]].all() and all((y[g, a] != y[g, b])[pub["away"][g]].mean() > .1 for g in range(12))
    assert np.array_equal(np.take_along_axis(host["replies"], host["shuffle"], 2), host["replies"]) and (host["shuffle"] != np.arange(FK.PAID)).mean() > .5
    assert (np.sort(host["shuffle"], 2) == np.arange(FK.PAID)).all()


def test_the_law_is_there(packed):
    """With the judge's keys the sensors can be undone and the changed twin follows the other binding, the stable one the donor's"""
    (pub, host, prv), F, words = packed
    for g in range(12):
        x = pub["asked"][g] / np.where(prv["unit"][g, 1] == 0, 1, prv["unit"][g, 1]) - prv["zero"][g, 1]
        d = pub["donor_X"][g] / np.where(prv["unit"][g, 0] == 0, 1, prv["unit"][g, 0]) - prv["zero"][g, 0]
        assert (prv["side"][g] * x[:, prv["column"][g]] > 0).astype(bool).tolist() == pub["away"][g].tolist()
        assert abs(d[:, :pub["d"][g]].mean()) < .05 and abs(d[:, :pub["d"][g]].std() - 1) < .05
        b, m = host["menu"][g], int(prv["node"][g])
        assert np.array_equal(b[prv["on_menu"][g]], pub["binding"][g]) and (b[0, 1 - m] == b[1, 1 - m]).all() and not set(b[0, m]) & set(b[1, m])
        # the three laws, put together again from the keys: a nearest neighbour in the donor's quantities foretells the labels
        every = {o: q for w in F for o, q in w.items()}
        f = [every[str(o)] for o in (*prv["ops"][g], prv["now"][g])]
        assert prv["copied"][g] == (prv["now"][g] == prv["ops"][g][1 - m]) and (prv["copied"][g] or prv["now"][g] not in prv["ops"][g])
        unit = [(lambda v: (v.mean(), v.std()))(q(*np.random.default_rng(5).normal(size=(2, 20000)))) for q in f]

        def see(z, ops, pairs):
            return np.stack([(f[o](z[:, i], z[:, j]) - unit[o][0]) / unit[o][1] for o, (i, j) in zip(ops, pairs)], 1)
        old, new = (np.array([p if q else p[::-1] for p, q in zip(x, w)]) for x, w in ((pub["binding"][g], (1, 1)), (prv["other"][g], (1, 1))))
        best = {}
        for w0 in (1, -1):                                                                   # the order in which a pair is written says nothing: all orders are tried
            for w1 in (1, -1):
                for w2 in (1, -1):
                    B, C = [old[0][::w0], old[1][::w1]], [old[0][::w0], old[1][::w1]]
                    C[m] = new[m][::w2]
                    train = see(d, (0, 1), B)
                    for kind, (ops, pairs) in {0: ((0, 1), B), 1: ((0, 1), C), 2: (tuple(2 if i == m else i for i in (0, 1)), [q[::w2] if i == m else q for i, q in enumerate(B)])}.items():
                        z = see(x[pub["away"][g]], ops, pairs)
                        near = pub["donor_y"][g][((z[:, None] - train[None]) ** 2).sum(-1).argmin(1)]
                        y = prv["yq"][g][list(prv["kind"][g]).index(kind)][pub["away"][g]]
                        best[kind] = max(best.get(kind, 0), float((near == y).mean()))
        assert min(best.values()) > .7, best
    assert 0 < prv["copied"].sum() < 12 and prv["like"].shape == (12, 4, 8, 3)
    for g in np.flatnonzero(~prv["copied"]):
        assert (np.nanmax(prv["like"][g][:, :, 2], 1) > .5).all()                             # its word is in every bank


def test_banks(packed):
    (pub, host, prv), F, words = packed
    w = prv["what"]
    for g in range(12):
        h = pub["history"][g]
        own = [{q for q in w[g, b] if q.startswith(f"{h}|")} for b in range(4)]
        assert len(own[0]) == 2 and len(own[1]) == len(own[2]) == 4 and not own[3]
        assert all(list(w[g, 0]).index(q) == list(w[g, 1]).index(q) == list(w[g, 2]).index(q) for q in own[0])
        assert len({q for q in w[g, 1] if q not in own[1]}) == 4
    lp = np.full((1, 12, 3, 256, 4), np.log(.25))
    assert np.allclose(FK.judge(pub, prv, lp), np.log(4))
    c = FK.opened(FK.compact(pub, 1))
    assert set(c) == set(pub) and np.abs(c["bank"] - pub["bank"]).max() < .002 and np.abs((c["donor_X"] - pub["donor_X"]) / np.maximum(pub["donor_X"].std(1, keepdims=True), 1e-6)).max() < .003


def test_no_word_is_lost():
    t = np.zeros((65, 65), np.float32)
    w = lambda *m: {str(i): t + i for i in m}
    words = [{"after 4": w(0, 1), "after 16": w(0, 5, 6, 7), "replay": w(0, 1, 5)}] + [{s: w(20 + i, 21 + i, 22 + i, 23 + i) for s in FK.STATE.values()} for i in (0, 10, 20)]
    use = [{s: {m: 1 for m in w_[s]} for s in w_} for w_ in words]
    for seed in range(20):
        T, what = FK.shelf(np.random.default_rng(seed), 0, words, use)
        for b, s in enumerate(FK.STATE):
            assert {q[2:] for q in what[b] if q.startswith("0|")} == set(words[0][FK.STATE[s]])
        assert all(len(set(row)) == 8 for row in what) and list(what[0]).index("0|1") == list(what[2]).index("0|1")

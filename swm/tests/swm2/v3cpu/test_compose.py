"""Several edits at once: the generator says the truth about its edits, the search finds two of them."""
import numpy as np

from swm2.investigation import episodes as E
from swm2.v3cpu import compose as CP, revise as RV


def test_edits_compose():
    X = np.arange(12.).reshape(2, 6)
    s = CP.apply(CP.apply(CP.start(6), ("exchange", 3, 1)), ("turn", 3, 3))
    assert (CP.view(X, s)[0] == [0, 3, 2, -1, 4, 5]).all()
    s = CP.apply(s, ("read", 0, 3))
    assert (CP.view(X, s)[0] == [-1, 3, 2, -1, 4, 5]).all() and len(CP.edits(6)) == 15 + 30 + 6


def test_the_private_state_explains_the_labels():
    for i in range(6):
        pub, host, prv = CP.group(("t", i), E.HELD_FAM)
        d, k, t = int(pub["d"]), int(pub["k"]), int(prv["telling"])
        at = {CP.SEVERAL[j]: q for q, j in enumerate(prv["kind"])}
        assert (host[:, 1 - t] == host[0, 1 - t]).all() and (host[at["no value"]] == host[at["four edits"]]).all()
        assert (prv["src"][at["holds"]][:d] == np.arange(d)).all() and (prv["map"][at["holds"]][:k] == np.arange(k)).all()
        a, b = host[at["holds"], t], host[at["four edits"], t]
        assert (a != b).mean() > .1


def test_search_finds_two_edits_and_counts_its_calls():
    r = np.random.default_rng(1)
    X = r.normal(0, 1, (300, 6)).astype(np.float32)
    f = lambda Z: .96 * np.eye(3)[np.searchsorted([-.6, .6], Z[:, 0] - .7 * Z[:, 1])] + .04 / 3
    truth = CP.apply(CP.apply(CP.start(6), ("exchange", 4, 0)), ("turn", 1, 1))
    y = np.array([2, 1, 0])[f(CP.view(X, truth)).argmax(1)]
    s = CP.Search(f, X[:40], y[:40], 3).beam(8, 2)
    p = s.answer(X[40:])
    assert -np.log(p[np.arange(260), y[40:]]).mean() < .25 and s.calls % 40 == 0 and s.calls <= 40 * (1 + 51 + 8 * 51)
    z = CP.Search(f, X[:40], y[:40], 3).random(4000, r)
    assert 4000 <= z.calls < 4000 + 40 * 64 and np.allclose(z.answer(X[40:]).sum(1), 1)

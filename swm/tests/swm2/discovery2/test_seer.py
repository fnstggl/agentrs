"""Seeing what is missing (after the freeze)."""
import numpy as np
import pytest

from swm2.discovery2 import graph as G
from swm2.discovery2 import induce as I
from swm2.discovery2 import labs as L
from swm2.discovery2 import lives as V
from swm2.discovery2 import rec as R
from swm2.discovery2 import scholar as Z
from swm2.discovery2 import seer as Y


def scene(family="longecho", split="surprise", index=1):
    w = L.cached(split, family, L.usable(split, family, index + 1, first=3000, limit=400)[0][index])[0]
    lab, r, sch = L.Lab(w, 1e9), R.rng("test seer"), Z.Scholar(V.load_library("base"), seed=0)
    b = sch.begin(lab.spec)
    for _ in range(6):
        b.add(lab.run(L.sample_action(lab.spec, r)))
    return sch, sch.update(b)


def test_same_search_as_the_frozen_one():
    sch, b = scene()
    for seed in (1, 2):
        assert I.invent(sch, b, I.Proposer(True), seed, 150) == Y.invent(sch, b, I.Proposer(True), seed, 150)


def test_dreams_look_only_at_the_first_half_and_never_at_the_real_error():
    sch, b = scene()
    s = Y.Scene(sch, b)
    P = Y.panel(12)
    e = Y.Eyes(s, P)
    a = Y.dreams(s, e, R.rng("d"), 10)[0]
    v = e.now()[0]
    s.parts[1] = (s.parts[1][0], s.parts[1][1], [q * 0 + 7 for q in s.parts[1][2]])           # the half that judges
    assert np.array_equal(v, Y.Eyes(s, P).now()[0])
    s.parts[0] = (s.parts[0][0], s.parts[0][1], [q * 0 + 3 for q in s.parts[0][2]])           # what is really left over
    assert np.array_equal(a, Y.dreams(s, Y.Eyes(s, P), R.rng("d"), 10)[0])


def test_view_does_not_depend_on_size_or_sign_of_the_error():
    sch, b = scene()
    e = Y.Eyes(Y.Scene(sch, b), Y.panel(12))
    x = R.rng("e").normal(size=len(e.G[0]))
    assert np.allclose(e.look(x, 0), e.look(-5 * x, 0), atol=1e-5)
    assert np.allclose(e.look(np.stack([x, 2 * x], 1), 0)[:, 1], e.look(x, 0), atol=1e-5)


def test_trees_of_the_recogniser_are_programs():
    st = {"panel": [], "mu": 0.0, "sd": 1.0, "layers": [(np.zeros((len(Y.PLACES) * len(Y.KIDS), 3)), np.zeros(len(Y.PLACES) * len(Y.KIDS)))], "base": np.zeros((len(Y.PLACES), len(Y.KIDS)))}
    p, r = Y.Seeing(Y.Seer(st)), R.rng("trees")
    T = p.seer.tables(np.zeros((1, 3)))[0]
    assert np.allclose(T.sum(-1), 1)
    seen = set()
    for _ in range(300):
        q = p.tree(r, T)
        assert G.size(q) > G.SIZE or G.ok(q, 3), q                                             # ``draw`` throws away what is too large
        seen |= {n[0] for _, n in G.paths(q)}
        d = p.draw(r, [], 3)[0]
        assert G.ok(d, 3)
    assert set(G.OPS) | set(G.MEMORY) <= seen
    assert all(0 <= a < len(Y.PLACES) and 0 <= c < len(Y.KIDS) for a, c in Y.nodes(q))


def test_offered_program_is_judged_like_any_other():
    sch, b = scene()
    good, _ = Y.invent(sch, b, I.Proposer(False), 1, offer=V.IDEAS["longecho"])
    none, _ = Y.invent(sch, b, I.Proposer(False), 1, offer=(("sin", ("mul", ("k", 9.0), ("s", 0))),))
    assert good and good["program"][0] == "delay" and none is None


@pytest.mark.parametrize("arm", list(Y.ARMS))
def test_arms_are_known(arm):
    assert set(Y.ARMS[arm]) <= {"slots", "tries", "climb", "seer", "offer"}

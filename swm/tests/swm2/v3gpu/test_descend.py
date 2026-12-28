"""Live recursion on the memory: the same improver under two names does the same; what is left is what was asked for; the parent memory is not touched by the improver's."""
import os
import sys

import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, lab as LAB, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/v3"))


def texts(name, n):
    g = G.randomly(KE.keys(name, n), name=name)
    return [g.text(i) for i in range(n)]


def test_the_same_improver_under_two_names_does_the_same():
    import descend as DE
    import memory as ME
    key, w, env, _ = T.problems("descend test", 4, W.TRAIN, most=2048)
    plan = LAB.Plan(updates=10, batch=32, final=10, purse=3000.0, whole=True)
    a, b = texts("one", 8), texts("two", 8)
    art, N, e, k, _ = DE.research([a, b, a], env, key, plan)
    same = lambda x, i, j: torch.equal(x[i * 4:(i + 1) * 4], x[j * 4:(j + 1) * 4])
    assert same(N.held, 0, 2) and same(N.spent, 0, 2) and not same(N.held, 0, 1) and N.N > 8
    L = [DE.left(N, s, 4, key) for s in range(3)]
    assert L[0] == L[2] and L[0]["best"] != L[1]["best"]
    first = {G.canon(t) for t in a}
    assert len(L[0]["new"]) == 4 and len(L[0]["blind"]) == 4
    best = N.held[:4].max(1).values
    want = [N.pick(N.held.argmax(1)[:, None]).text(i) for i in range(4)]
    assert L[0]["best"] == want and bool((best > -9).all())
    assert all(int(N.born[i, N.held[i].masked_fill(N.born[i] == 0, -1e9).argmax()]) > 0 for i in range(4)) and first
    out, paid = DE.improve({"x": (a, L[0]["best"]), "y": (a, L[2]["best"]), "z": (a, L[1]["best"])}, "descend rate", 4, LAB.Plan(updates=10, batch=32), size=8)
    assert out["x"] == out["y"] and paid["x"] == paid["y"]
    allowed = {G.canon(t) for t in DE.union(a, L[1]["best"])}
    assert {G.canon(t) for t in out["z"]} <= allowed and len(out["z"]) == 8


def test_new_means_a_computation_nobody_handed_down():
    import descend as DE
    key, w, env, _ = T.problems("descend copies", 6, W.TRAIN, most=2048)
    a = texts("one", 8)
    N = DE.research([a], env, key, LAB.Plan(updates=10, batch=32, final=10, purse=6000.0, whole=True))[1]
    paid = [{G.canon(N.pick(torch.full((6, 1), j, device="cuda")).text(i)) for j in range(N.N) if float(N.held[i, j]) > LAB.NEVER / 2 and int(N.born[i, j]) > 0} for i in range(6)]
    known = a + DE.left(N, 0, 6, key, a)["new"]                                              # what was best a moment ago is now handed down too
    have = {G.canon(t) for t in known}
    new = DE.left(N, 0, 6, key, known)["new"]
    assert new and not have & {G.canon(t) for t in new} and all(any(G.canon(t) in p for p in paid) for t in new)


def test_union_counts_a_computation_once():
    import descend as DE
    a = texts("one", 6)
    assert DE.union(a, a[::-1], a[:2]) == DE.union(a)

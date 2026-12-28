"""The language, its interpreter and its derivatives."""
import json

import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, standalone as SA

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def gen(s=0):
    return torch.Generator(DEV).manual_seed(s)


def chance(M, s):
    return G.randomly(KE.keys(s, M, DEV))


def test_everything_the_random_writer_says_is_in_the_language_and_every_operation_occurs():
    g = chance(4096, 0)
    assert not g.wrong().any()
    seen = torch.bincount(g.op.flatten(), minlength=len(G.NAMES))
    assert (seen > 0).all()
    live = {x["name"] for x in G.Plan(g, torch.zeros(4096, dtype=torch.long, device=DEV), 1).groups}
    assert live == set(G.NAMES[1:]) - {"shift", "now"}


def test_a_graph_survives_its_written_form_and_nonsense_is_refused():
    g = chance(200, 1)
    t = [g.text(i) for i in range(200)]
    b = G.parse(t).to(DEV)
    assert [b.text(i) for i in range(200)] == t
    ok = {"nodes": [["mean", "x"], ["lin", "n0", 0]]}
    G.parse(json.dumps(ok))
    for bad in ({"nodes": [["lin", "x", 0]]},                                                # no vector
                {"nodes": [["mean", "x"], ["mean", "n0"]]},                                  # a vector has no positions
                {"nodes": [["mean", "n1"], ["mean", "x"]]},                                  # reads what comes later
                {"nodes": [["mean", "x"], ["lin", "n0", 6]]},                                # no such slot
                {"nodes": [["mean", "x"], ["add", "n0", "v"]]},                              # carried state without rounds
                {"nodes": [["mean", "x"]], "rounds": 3},
                {"nodes": [["read", "x", "x"], ["mean", "n0"]]},
                {"nodes": [["mean", "x"]] * 13}):
        with pytest.raises(ValueError):
            G.parse(json.dumps(bad))


def reference(g, i, P, X):
    """One graph run plainly, node by node and round by round, by the separate code of standalone.py."""
    d = json.loads(g.text(i))
    return SA.answer(d["nodes"], d, {k: v[i] for k, v in P.items()}, X)


def test_the_plan_computes_what_the_graphs_say_and_its_gradients_are_those_of_autograd():
    M, B, n = 300, 3, 5
    g = chance(M, 2)
    prob = torch.arange(M, device=DEV) % B
    p = G.Plan(g, prob, B)
    P = G.fresh(KE.keys(3, M, DEV), 4).map(lambda x: (x * .5).double())
    P = P.map(lambda x: x + .05 * torch.randn(x.shape, generator=gen(5), device=DEV, dtype=torch.float64))
    X, y = torch.randn(B, n, G.L, G.H, generator=gen(4), device=DEV, dtype=torch.float64), torch.randint(3, (B, n), generator=gen(4), device=DEV)
    w, cl = torch.rand(B, n, generator=gen(6), device=DEV, dtype=torch.float64), torch.tensor([[True, True, True, False]] * B, device=DEV)
    w[1, 3:] = 0
    Q = P.map(lambda x: x.clone().requires_grad_())
    loss, grad = p.grad(P, X, y, w, cl)
    with torch.enable_grad():
        ls = []
        for i in range(M):
            z = reference(g, i, Q, X[prob[i]])
            ls.append(-(z.masked_fill(~cl[0], -1e9).log_softmax(-1).gather(1, y[prob[i]][:, None])[:, 0] * w[prob[i]]).sum() / w[prob[i]].sum())
        ls = torch.stack(ls)
        ref = torch.autograd.grad(ls[torch.isfinite(ls)].sum(), list(Q.values()), allow_unused=True)
    ok = torch.isfinite(ls) & (ls.abs() < 1e6)
    assert ok.sum() > 290 and torch.allclose(loss[ok], ls[ok], rtol=1e-9)
    for (k, a), b in zip(grad.items(), ref):
        a, b = a[ok].flatten(1), b[ok].flatten(1)
        assert ((a - b).norm(dim=1) <= 1e-7 * (1 + b.norm(dim=1))).all(), k


def test_nothing_leaks_between_graphs_and_unused_parameters_stay_untouched():
    M = 256
    g = chance(M, 7)
    X = torch.randn(2, 6, G.L, G.H, generator=gen(8), device=DEV)
    prob, P = torch.arange(M, device=DEV) % 2, G.fresh(KE.keys(9, M, DEV), 4)
    z = G.Plan(g, prob, 2).forward(P, X)
    half = torch.arange(0, M, 3, device=DEV)
    alone = G.Plan(g.pick(half), prob[half], 2).forward(P.map(lambda x: x[half]), X)
    assert torch.allclose(z[half], alone, atol=1e-3, rtol=1e-3, equal_nan=True)
    Y = X.clone()
    Y[1] += 1
    z2 = G.Plan(g, prob, 2).forward(P, Y)
    assert torch.equal(z2[prob == 0].nan_to_num(), z[prob == 0].nan_to_num())
    p = G.Plan(g, prob, 2)
    grad = p.grad(P, X, torch.zeros(2, 6, dtype=torch.long, device=DEV), torch.ones(2, 6, device=DEV), torch.ones(2, 4, dtype=torch.bool, device=DEV))[1]
    moved = sum((v.flatten(2) != 0).any(2).sum(1) for k, v in grad.items() if k in ("W", "F", "P", "C"))
    slots = [len({(G.KIND[G.NAMES[o]], int(s)) for o, s in zip(g.op[i].tolist(), g.slot[i].tolist()) if G.NAMES[o] in G.KIND}) for i in range(M)]
    assert (moved <= torch.tensor(slots, device=DEV)).all() and (p.size >= 68).all()


def test_the_dense_network_of_before_is_one_graph_of_the_language():
    """Same weights in v2's dense child (child.py) and in flat, relu, reader: same loss, same gradient."""
    from swm2.investigation import child as CH
    n, C = 11, 4
    g = G.parse('{"nodes": [["flat", "x", 0], ["relu", "n0"]]}').to(DEV)
    P = G.fresh(KE.keys(5, 1, DEV), C).map(lambda x: (x + .1).double())
    X, y = torch.randn(1, n, G.L, G.H, dtype=torch.float64, device=DEV), torch.randint(C, (1, n), device=DEV)
    old = [P["F"][:, 0], P["Fb"][:, 0][:, None], P["O"][:, 0], P["Ob"][:, 0][:, None]]
    old = [x.clone().requires_grad_() for x in old]
    l = CH.nll(old, X.flatten(2), y)
    ref = torch.autograd.grad(l.sum(), old)
    loss, grad = G.Plan(g, torch.zeros(1, dtype=torch.long, device=DEV), 1).grad(P, X, y, torch.ones(1, n, dtype=torch.float64, device=DEV), torch.ones(1, C, dtype=torch.bool, device=DEV))
    assert torch.allclose(loss, l, rtol=1e-12)
    for a, b in zip((grad["F"][:, 0], grad["Fb"][:, :1], grad["O"][:, 0], grad["Ob"]), ref):
        assert torch.allclose(a, b, rtol=1e-10)


def test_the_name_of_a_computation_ignores_what_does_not_compute():
    t = lambda **k: G.canon(json.dumps(k))
    a = t(nodes=[["flat", "x", 0], ["flat", "x", 1], ["mul", "n0", "n1"]], out="n2")
    assert a == t(nodes=[["flat", "x", 1], ["abs", "x"], ["flat", "x", 0], ["mul", "n0", "n2"]], out="n3", rounds=4, v="n0", s="s")
    assert a != t(nodes=[["flat", "x", 0], ["mul", "n0", "n0"]], out="n1")                      # one tensor used twice is another computation
    assert t(nodes=[["now", "x"], ["add", "n0", "v"]], out="n1", rounds=8, v="n1", s="s") != t(nodes=[["now", "x"], ["add", "n0", "v"]], out="n1", rounds=8, v="n0", s="s")


def test_small_changes_are_sentences_and_change_what_they_say():
    key = KE.keys("edits", 4096)
    base, other = G.randomly(key, name="base"), G.randomly(key, name="other")
    g, kind, at = G.mutate(key, base, other)
    assert not g.wrong().any()
    F = G.Graphs.F
    same = torch.stack([(getattr(g, f) == getattr(base, f)).view(len(g), -1).all(1) for f in F]).all(0)
    assert float(same.float().mean()) < 0.03
    n = lambda x: (x.op > 0).sum(1)
    assert set(kind.tolist()) == set(range(len(G.EDITS)))
    d = n(g) - n(base)
    assert float((d[kind == 2] == 1).float().mean()) > 0.95 and float((d[kind == 3] == -1).float().mean()) > 0.75      # where the last vector went, one is read off again
    assert bool((d[kind == 3] <= 0).all())
    pt = kind == 1
    diff = sum((getattr(g, f) != getattr(base, f)).sum(1) for f in ("op", "a", "b", "c", "slot"))
    assert float(diff[pt].float().median()) <= 2 and bool((n(g) == n(base))[pt].float().mean() > 0.85)
    assert bool((g.rounds != base.rounds)[kind == 4].all()) and bool((g.rounds == base.rounds)[kind != 4].all())
    before = torch.arange(G.N, device="cuda")[None] < at[:, None]
    for i in (0, 1, 2, 3, 5):                                                                # nothing before the place changes
        assert bool(((g.op == base.op) | ~before)[kind == i].all())


def test_nodes_that_matter():
    g = G.parse(['{"nodes": [["lin", "x", 0], ["relu", "x"], ["mean", "n0"]], "rounds": 1}', '{"nodes": [["mean", "x"], ["tanh", "v"], ["add", "n0", "n1"]], "rounds": 2, "v": "n2", "s": "s"}']).to("cuda")
    assert G.alive(g)[:, :3].tolist() == [[True, False, True], [True, True, True]]

"""The adapter of the trained writer: same start as the original path, no look ahead, repeated rows are no evidence, moved coordinates are the same function"""
import os

import numpy as np
import pytest
import torch

from swm2.investigation import child as CH
from swm2.investigation import episodes as E
from swm2.investigation import investigator as I
from swm2.investigation import meta as M
from swm2.v3cpu import coords as CO
from swm2.v3cpu import host as H
from swm2.v3cpu import panel as PA
from swm2.v3cpu import state as ST
from swm2.v3cpu import views as VI
from swm2.v3cpu import work as WO
from swm2.v3cpu import writer as W

torch.set_num_threads(1)
PRICE = WO.Table({"write": {"8": 100}, "study": {"8": 10}, "predict": {"8": 5}, "believe": {"8": 1}})


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    m = I.Investigator(core="flat", d=64, blocks=2, slots=8)                                 # untrained: these are tests of bookkeeping
    with torch.no_grad():
        m.rule[-1].weight.normal_(0, 0.05)
    return m.eval()


@pytest.fixture(scope="module")
def host():
    return H.Host("mech", 6, 2000)


def test_the_start_is_the_original_path_at_eight_rows(net, host):
    it = E.items(("v3 fork", "mech", 2000), 6, 128, 128, 0.0, None, "all", E.TRAIN_FAM)
    ep = I.tensors(E.pack(it, 128, 8))
    with torch.no_grad():
        P, w, z = net(ep)
    old = I.logp(I.study(P, z, ep, 8, net.K, exact=False), ep["Xq"], ep, net.K)
    for i in range(6):
        a = W.Writer(net, host.k[i], host.d[i], PRICE)
        b, _ = a.start([(x, y) for _, x, y in host.rows(i, 8)], 0)
        f = ST.unpack(a.predict(b, host.questions(i)[1])[0])
        assert np.abs(f["lp"] - old[i, :, :, :host.k[i]].double().numpy()).max() < 2e-3      # batch of 6 against batch of 1
        assert np.abs(f["logw"] - w[i].numpy()).max() < 2e-3


def test_nothing_before_a_row_depends_on_it(net, host):
    i, rows = 1, host.rows(1, 32)
    other = [(j, x, (y + (j >= 24)) % host.k[i]) for j, x, y in rows]
    for cfg in PA.VARIANTS.values():
        a = W.Writer(net, host.k[i], host.d[i], PRICE, **cfg)
        r = [PA.fork.run(a, q, seed=0, query_ids=[999], grade=lambda s: (0.0, 1), cap=10 ** 9)["active32"]["trace"] for q in (rows, other)]
        assert r[0][:2] == r[1][:2] and r[0][2]["forecast"] == r[1][2]["forecast"] and r[0][2]["after"] != r[1][2]["after"]


def test_repeated_rows_are_not_new_evidence(net, host):
    i, a = 2, W.Writer(net, host.k[2], host.d[2], PRICE, beliefs="exact")
    xy = [(x, y) for _, x, y in host.rows(i, 16)]
    b, _ = a.start(xy[:8], 0)
    f, _ = a.predict(b, [x for x, _ in xy[:8]])
    again, _ = a.update(b, f, xy[:8], True)
    assert np.allclose(ST.unpack(again)["logw"], ST.unpack(b)["logw"], atol=1e-12)
    f, _ = a.predict(b, [x for x, _ in xy[8:]])
    new, _ = a.update(b, f, xy[8:], True)
    lp = ST.unpack(f)["lp"][:, np.arange(8), [y for _, y in xy[8:]]].sum(1)
    w = ST.unpack(b)["logw"] + lp
    assert np.allclose(ST.unpack(new)["logw"], w - np.log(np.exp(w).sum()), atol=1e-9)
    c, _ = a.compute(b, a.steps)                                                             # eight rows shown twice weigh like eight rows shown once
    for q in ("P0", "P2"):
        assert np.abs(ST.unpack(c)[q] - ST.unpack(again)[q]).max() < 1e-4


def test_moved_coordinates_are_the_same_function_and_the_same_gradient():
    r = np.random.default_rng(0)
    X = r.normal(size=(40, 5)) * [1, 10, 0.1, 3, 2] + [0, 5, -2, 1, 0]
    X[:8, 3] = 1.0                                                                           # never varied in the first eight rows
    old, new = CO.fit(X[:8]), CO.fit(X)
    P = [p.numpy() for p in CH.random_init(E.D, 12, E.C, 3, torch.Generator().manual_seed(0))]
    y = torch.as_tensor(r.integers(0, 5, 40))[None].expand(3, -1)

    def grad(P, t):
        q = [torch.as_tensor(p).requires_grad_(True) for p in P]
        x = torch.as_tensor(CO.apply(X, *t, E.D))[None].expand(3, -1, -1)
        z = CH.forward(q, x)
        return z.detach().numpy(), [g.numpy() for g in torch.autograd.grad(CH.nll(q, x, y).sum(), q)]
    z0, g0 = grad(P, old)
    P1, m1, v1 = CO.carry(P, g0, [g ** 2 for g in g0], old, new)
    z1, g1 = grad(P1, new)
    few = np.abs(CO.apply(X, *old, E.D)).max(1) < CO.CLIP
    assert np.abs(z0 - z1)[:, few].max() < 1e-3
    live = np.flatnonzero(old[1] > 0)
    assert np.abs(m1[0][:, live] - g1[0][:, live]).max() < 0.05 * np.abs(g1[0]).max() or not few.all()
    assert (P1[0][:, 3] == 0).all()


def test_equal_contents_are_equal_bytes():
    a = {"b": np.arange(3), "a": np.ones((2, 2), np.float32)}
    assert ST.pack(a) == ST.pack(dict(reversed(a.items())))
    assert all((ST.unpack(ST.pack(a))[k] == a[k]).all() for k in a)
    with pytest.raises(ValueError):
        ST.pack({"a": np.array([object()])})


@pytest.mark.skipif(not os.path.exists(os.path.join(M.ART, "main.flat.1.pt")), reason="trained writer not on this machine")
def test_the_trained_writer_runs_through_the_owners_driver(host):
    m = M.load("main.flat.1")
    rows = PA.learned(host, 0, m, PRICE, 1, {"built": {}, "exact": dict(beliefs="exact")})
    v = {(r["variant"], r["arm"]): r for r in rows}
    assert v["built", "active32"]["loss"] == v["built", "noedit32"]["loss"]                  # this learner has no way to change its structure
    assert {r["distinct"] for r in rows if r["arm"] in ("replay32", "compute32")} == {8}
    assert v["built", "active32"]["cost"] == v["built", "replay32"]["cost"]


def test_views_turn_only_the_inputs(host):
    """Distances between rows stay (rotation and permutation), the forest does not care about a permutation, labels and row numbers are the same"""
    o, p, r = [VI.View(host, v) for v in VI.VIEWS]
    moved = 0
    for i in range(6):
        A, B, C = [np.stack([x for _, x, _ in w.rows(i, 32)] + w.questions(i)[1]) for w in (o, p, r)]
        assert [(j, y) for j, _, y in o.rows(i, 32)] == [(j, y) for j, _, y in r.rows(i, 32)]
        D = lambda X: ((X[:, None] - X[None]) ** 2).sum(-1)
        assert np.allclose(D(A), D(C), atol=1e-6) and np.allclose(D(A), D(B), atol=1e-6)
        assert sorted(map(tuple, np.sort(A, 1).round(6))) == sorted(map(tuple, np.sort(B, 1).round(6)))
        moved += r.turned(i) >= 2 and not np.allclose(A, C)
        first = host.rows(i, 8)
        mu, sd = CO.fit(np.stack([x for _, x, _ in first]))
        assert np.allclose(A[:8], CO.apply(np.stack([x for _, x, _ in first]), mu, sd, E.D)[:, :host.d[i]], atol=1e-6)
    assert moved >= 4

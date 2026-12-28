"""Memory of mechanisms: spaces of laws (``laws``) and learned trust in recognition (``recall``)."""
import math

import numpy as np
import pytest
import torch

from swm2.discovery2 import labs as L
from swm2.discovery2 import laws as W
from swm2.discovery2 import recall as C
from swm2.discovery2.labs import rng

torch.set_num_threads(1)


def pack(family, n, runs=6, first=0):
    """Practice worlds of one kind in the form of ``packs``."""
    out = []
    for i in L.usable("train", family, n, first=first, limit=100)[0]:
        w, _, _ = L.cached("train", family, i)
        lab, r = L.Lab(w, 1e9), rng("test recall", *w.key)
        out.append((lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(runs)]))
    N, M = out[0][0]["N"], out[0][0]["M"]
    q = [W.pad(o, s) for s, o in out]
    full = lambda x, T: np.concatenate([x, np.repeat(x[:, -1:], T - x.shape[1], 1)], 1)
    return {"family": np.array([family] * n), "N": np.array([N] * n), "M": np.array([M] * n), "dt": np.array([s["dt"] for s, _ in out]), "n": np.array([[o["T"] for o in b] for _, b in out]),
            "y": np.stack([full(a[0].numpy(), 25) for a in q]), "U": np.stack([np.concatenate([a[1].numpy(), np.zeros((runs, 24 - a[1].shape[1], M))], 1) for a in q]), "sig": np.stack([np.repeat(a[2].numpy()[None], runs, 0) for a in q])}


@pytest.fixture(scope="module")
def space():
    D = pack("vdp", 8)
    return D, *W.learn(D, "vdp", R=6, h=32, rounds=8, steps=30)


def world(family="vdp", index=500, k=6):
    i = L.usable("train", family, 1, first=index, limit=50)[0][0]
    w, j, _ = L.cached("train", family, i)
    lab, r = L.Lab(w, 1e9), rng("test recall", 1, *w.key)
    return w, j, lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(k)]


def error(j, Y):
    return float(np.log(np.mean(j.errors(Y) ** 2) + 0.01))


def test_a_kind_once_learned_is_found_again_in_a_new_law(space):
    _, K, h = space
    w, j, spec, obs = world()
    s, b = W.fit(K, obs[:2], spec)
    assert h["loss"][-1] < h["loss"][0]
    assert error(j, W.predict(K, b[0], spec, j.y0, j.U, w.T_long)) < -1.5
    own = error(j, W.predict(K, b[0], spec, j.y0, j.U, w.T_long))
    assert error(j, C.usual(K, s, b[0], spec, (j.y0, j.U, w.T_long))) > own + 0.3           # the numbers of this world matter


def test_evidence_is_exact_regression():
    """Marginal likelihood of ``score`` against the dense formula."""
    torch.manual_seed(0)
    K = W.Kind(2, 1, 3, 8)
    y, U, sig, live = torch.randn(1, 2, 6, 2), torch.randn(1, 2, 5, 1), torch.full((1, 2), 0.1), torch.ones(1, 2, 5)
    s, c, _ = W.score(K, y, U, sig, live, 0.1)
    with torch.no_grad():
        G = K.fields(W.traces(y[0, :, :-1], U[0], 0.1, K.ltau.exp())).reshape(-1, 2, 4).double()
        r = ((y[0, :, 1:] - y[0, :, :-1]) / 0.1).reshape(-1, 2).double()
        v = torch.exp(K.logs).double() + 2 * (sig[0].double() / 0.1) ** 2
        X, t, n = torch.cat([G[:, i, 1:] for i in range(2)]), torch.cat([r[:, i] - G[:, i, 0] for i in range(2)]), len(r)
        S = X @ X.T + torch.diag(torch.cat([v[i].expand(n) for i in range(2)]))
        dense = -0.5 * t @ torch.linalg.solve(S, t) - 0.5 * torch.linalg.slogdet(S)[1]
    assert abs(float(s[0]) - float(dense)) < 1e-2 or abs(float(s[0]) - float(dense) + 0.5 * 2 * n * math.log(2 * math.pi)) < 1e-2


def test_roles_do_not_depend_on_the_names_of_channels(space):
    _, K, _ = space
    w, _, spec, obs = world()
    p = np.array([2, 0, 1])
    turned = [dict(o, y=o["y"][:, p], sigma=np.asarray(o["sigma"])[p]) for o in obs]
    s2 = dict(spec, size=np.asarray(spec["size"])[p])
    assert abs(W.fit(K, obs, spec)[0] - W.fit(K, turned, s2)[0]) < 1e-2


def test_levels_hide_the_own_kind():
    s = {("a/31", l): (l,) for l in C.LEVELS if l} | {("b/31", l): (l,) for l in C.LEVELS if l}
    V = C.variants(s, "a")
    assert "a/31" not in V[0] and V[4]["a/31"] == (4,) and all(v["b/31"] == (60,) for v in V.values())


def test_the_rest_is_silent_where_nothing_is_left(space):
    _, K, _ = space
    w, j, spec, obs = world(k=6)
    b = W.fit(K, obs, spec)[1][0]
    r = W.Rest(K, b, obs, spec)
    assert all(g >= 0 for g in r.gain)
    a, c = (error(j, W.predict(K, b, spec, j.y0, j.U, w.T_long, q)) for q in (None, r))
    assert c < a + 0.3


def test_answers_and_signs_fit_together(space, monkeypatch):
    """No sign may use the questions' truth: the same signs come out whatever the truth is, and the general belief is always first."""
    from swm2.discovery2 import grown
    from swm2.discovery2.rec import art
    import os
    if not os.path.exists(art("P_E4.kernel.s0.pkl")):
        pytest.skip("needs the practised learner")
    D, K, _ = space
    w, j, spec, obs = world(k=3)
    with grown.inside("after"):
        x = C.World(spec, obs, "E4.kernel.s0", grown.Base("E4.kernel.s0"))
        P, S, names = C.beliefs(x, {"vdp/31": (K, 8, 1.0)}, 3, 2, (j.y0, j.U, w.T_long))
        P0, S0, none = C.beliefs(x, {}, 3, 2, (j.y0, j.U, w.T_long))
    assert P.shape == (3, len(j.y0), w.T_long + 1, w.N) and S.shape == (3, len(j.y0), len(C.SIGNS)) and np.isfinite(S).all()
    assert names == ["vdp/31"] and none == [] and np.allclose(P[0], P0[0]) and (S[0, :, 0] == 0).all() and (S[1:, :, 0] == 1).all()

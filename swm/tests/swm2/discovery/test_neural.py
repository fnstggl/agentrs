"""The neural learners compute what they claim to compute: right gradients, no look into the future, no dependence on entity numbering, no cheating by the metric."""
import numpy as np
import pytest
import torch

from swm2.discovery import broken as B
from swm2.discovery import detect as D
from swm2.discovery import episodes as EP
from swm2.discovery import neural as N

KINDS = ["solve", "sie", "fast", "rwm", "gd", "tied", "refine", "recall"]


@pytest.fixture(scope="module")
def data():
    r = [EP.episode((("unit", f, i)), K=4, Q=2)[0] for f in ("power", "trail", "cut", "store") for i in range(3)]
    return EP.groups([x for x in r if x is not None])


@pytest.fixture
def double():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def small(kind, seed=0):
    return N.Learner(kind, B=6, mem=3, width=12, D=8, iters=2, seed=seed)


def as_double(b):
    f = lambda v: v.double() if torch.is_tensor(v) and v.is_floating_point() else v
    return {k: ({a: f(x) for a, x in v.items()} if isinstance(v, dict) else f(v)) for k, v in b.items()}


@pytest.mark.parametrize("kind", KINDS)
def test_gradient_matches_finite_differences(kind, data, double):
    m = small(kind)
    r = np.random.default_rng(0)
    for g in data.values():
        b = as_double(N.batch(g, np.arange(3), np.arange(3)))
        with torch.no_grad():                                                                # away from the flat start
            for p in m.parameters():
                p.add_(0.05 * torch.tensor(r.normal(size=tuple(p.shape))))
        m.zero_grad()
        m.loss(b)[0].backward()
        v = [torch.tensor(r.normal(size=tuple(p.shape))) for p in m.parameters()]
        an = float(sum((p.grad * d).sum() for p, d in zip(m.parameters(), v)))

        def at(e):
            with torch.no_grad():
                for p, d in zip(m.parameters(), v):
                    p.add_(e * d)
                l = float(m.loss(b)[0])
                for p, d in zip(m.parameters(), v):
                    p.sub_(e * d)
            return l
        nu = (at(1e-5) - at(-1e-5)) / 2e-5
        assert abs(an - nu) < 1e-4 * max(1, abs(nu)), (kind, an, nu)


@pytest.mark.parametrize("kind", KINDS)
def test_belief_never_sees_later_runs(kind, data):
    m = small(kind)
    g = next(iter(data.values()))
    b1, b2 = N.batch(g, np.arange(3)), N.batch(g, np.arange(3))
    for k in ("y", "u"):
        b2["runs"][k][:, 2:] = b2["runs"][k][:, 2:] * -3 + 0.7
    with torch.no_grad():
        c1, c2 = m.adapt(b1["runs"], b1["dt"]), m.adapt(b2["runs"], b2["dt"])
    for k in range(3):
        assert torch.allclose(c1[k][0], c2[k][0], atol=1e-6)
    assert not torch.allclose(c1[3][0], c2[3][0], atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_entity_numbering_is_irrelevant(kind, data):
    m = small(kind)
    g = next(iter(data.values()))
    ix = np.flatnonzero(g["n"] == np.bincount(g["n"]).argmax())[:3]
    a = N.batch(g, ix)
    n = a["runs"]["y"].shape[-1]
    p = torch.tensor(np.random.default_rng(1).permutation(n))
    b = N.batch(g, ix)
    for part in ("runs", "q"):
        for k, v in b[part].items():
            b[part][k] = v[..., p][..., p, :] if k == "adj" else v[..., p]
    with torch.no_grad():
        assert torch.allclose(m.loss(a)[1], m.loss(b)[1], atol=2e-3, rtol=2e-3)


def test_metric_is_one_without_knowledge(data):
    """With an empty belief the unexplained share is exactly one, so any score below it was earned."""
    m = small("solve")
    for g in data.values():
        with torch.no_grad():
            assert torch.allclose(m.loss(N.batch(g, np.arange(3)))[1][:, 0], torch.ones(3), atol=1e-4)


@pytest.mark.parametrize("seed", range(3))
def test_every_broken_learner_is_caught(seed):
    r = B.self_test(seed)
    assert len(r) == 10
    assert not [k for k, v in r.items() if not v[2]], r


def test_detectors_on_plain_numbers():
    z = np.zeros(50)
    assert D.evidence(z + 0.1, z + 1, {"scrambled": z + 1.0})["flags"] == []
    assert D.evidence(z + 0.1, z + 1, {"scrambled": z + 0.1})["flags"] == ["gain_without_correct_evidence"]
    assert D.evidence(z + 1, z + 1, {})["flags"] == ["ignores_observations"]


@pytest.mark.parametrize("family", ["trail", "cut", "gyro"])
def test_rollout_obeys_the_equation_used_in_training(family):
    """Rates recomputed from a predicted trajectory with the training code must equal the rates the rollout used."""
    from swm2.discovery import neural_agent as NA
    from swm2.discovery import worlds as W
    w = W.World("unit", family, 1)
    lab = W.Lab(w, None, budget=1e9)
    r = np.random.default_rng(3)
    acts = lab.sample(r, 3)
    c = NA.planned(W.canon(lab.spec, acts, w.T), w.T)
    m = small("solve")
    N_, S = w.N, w.N + w.M + 1
    coef = torch.tensor(r.normal(0, 0.2, (3, N_, S, 6)), dtype=torch.float32)
    X, Y = m.rollout(coef, c, w.T, w.dt)
    t = lambda a: torch.tensor(np.moveaxis(a, -1, 0).copy(), dtype=torch.float32)
    y = t(Y)
    run = dict({k: c[k] for k in ("u", "on", "cl", "adj", "pres")}, y=y, x=torch.zeros_like(y) if X is None else t(X))
    with torch.no_grad():
        d, rate, wt = N.prepare(run, torch.full((3,), w.dt))
        psi, _, _ = m.activations(d)                                                         # [L,N,Q,S,B]
        want = torch.einsum("lnqsb,lnsb->lqn", psi, coef)
    ok = (y[:, 1:].abs() < 11).reshape(rate.shape) & (wt > 0)
    assert float((rate - want).abs()[ok].max()) < 5e-3 * (1 + float(rate.abs()[ok].max()))


def test_learned_correction_starts_at_the_closed_form(data):
    a, b = small("solve"), small("refine")
    with torch.no_grad():
        for p in a.parameters():
            p.add_(0.1 * torch.randn_like(p))
    N.adopt(b, N.save(a))
    with torch.no_grad():
        for g in data.values():
            x = N.batch(g, np.arange(3))
            assert torch.allclose(a.loss(x)[1], b.loss(x)[1], atol=1e-4)


def test_redescription_keeps_the_physics(data):
    """A turned frame must keep all distances, and other units must scale rates like states."""
    r = np.random.default_rng(0)
    for g in data.values():
        a, b = N.batch(g, np.arange(3)), N.vary(N.batch(g, np.arange(3)), r, 0.0, 1.0)
        n = lambda v: (v ** 2).sum(-2)
        assert torch.allclose(n(a["runs"]["y"]), n(b["runs"]["y"]), atol=1e-3, rtol=1e-3)
        if a["kin"]:
            d = lambda x: ((x[..., :, None] - x[..., None, :]) ** 2).sum(-3)
            assert torch.allclose(d(a["runs"]["x"]), d(b["runs"]["x"]), atol=1e-3, rtol=1e-3)
        c = N.vary(N.batch(g, np.arange(3)), r, 0.5, 0.0)
        q = c["runs"]["y"].flatten(1).norm(dim=1) / a["runs"]["y"].flatten(1).norm(dim=1)
        assert torch.allclose(c["q"]["y"], a["q"]["y"] * q.view(-1, 1, 1, 1, 1, 1), rtol=1e-3, atol=1e-3)
        assert torch.allclose(c["runs"]["u"], a["runs"]["u"])


def test_curves_keep_the_stored_order(data):
    m = N.Learner("solve", seed=0)
    f, c = N.curves(m, data, bs=5)
    _, z = N.futures(m, data, ks=(2,), bs=5)
    assert f.tolist() == [x for g in data.values() for x in g["family"].tolist()]
    at = 0
    for g in data.values():
        for i in (0, len(g["n"]) - 1):
            one = {"g": {a: (v[i:i + 1] if isinstance(v, np.ndarray) else v) for a, v in g.items()}}
            assert np.allclose(N.curves(m, one)[1][0], c[at + i], atol=2e-3), i
            assert np.allclose(N.futures(m, one, ks=(2,))[1][0], z[at + i], atol=5e-3), i
        at += len(g["n"])


def test_unrolled_future_is_differentiable_and_matches_the_simulator_time_axis(data):
    """Whole-future practice must reach the slow network, and with zero coefficients the future is 'nothing acts' (error 1 for levels and speeds)."""
    m = N.Learner("solve", seed=0)
    r = np.random.default_rng(0)
    for g in data.values():
        b = N.batch(g, np.arange(3), None, 2, r)
        m.zero_grad()
        z = m.adapt(b["runs"], b["dt"], [4])
        (w := m.future(b, [z[4]], [4], 10)).mean().backward()
        assert torch.isfinite(w).all() and sum(float(p.grad.abs().sum()) for p in m.slow.parameters() if p.grad is not None) > 0
        zero = [(z[4][0] * 0, z[4][1], z[4][2])]
        assert torch.allclose(m.future(b, zero, [4]), torch.ones(3, 1), atol=0.05)

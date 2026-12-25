"""The neural learners compute what they claim to compute: right gradients, no look into the future, no dependence on entity numbering, no cheating by the metric."""
import numpy as np
import pytest
import torch

from swm2.discovery import broken as B
from swm2.discovery import detect as D
from swm2.discovery import episodes as EP
from swm2.discovery import neural as N

KINDS = ["solve", "sie", "fast", "rwm", "gd", "tied"]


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

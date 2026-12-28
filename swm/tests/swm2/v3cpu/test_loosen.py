"""An operation that outgrows the space, and its rival"""
import numpy as np
import pytest
import torch

from swm2.v3cpu import invent as IN
from swm2.v3cpu import loosen as LO
from swm2.v3cpu import space as SP
from test_stream import Lived


def bent(a, b):
    return np.where(np.abs(a) < np.abs(b), a, b)


@pytest.fixture(scope="module")
def case():
    torch.manual_seed(0)
    s = SP.train(0, steps=600, d=5, width=48).eval()
    O = [IN.Origin(Lived(bent, 70 + j, T=5, n=32)) for j in range(9)]
    first = SP.refind(s, O[:6], SP.Point(s, torch.zeros(5)), tries=60, steps=10, wide=15)[0]
    return s, O, first


def test_a_free_function_explains_more_also_in_origins_it_was_not_fitted_to(case):
    s, O, p = case
    f, zero = LO.loosen(p, O[:6], steps=60), LO.Loose(p)
    X = LO.seated(p, O[6:])
    with torch.no_grad():
        assert float(LO.explained(f, *X)) > float(LO.explained(p, *X)) + 2 and abs(float(LO.explained(zero, *X)) - float(LO.explained(p, *X))) < 1e-3
    a, b = np.random.default_rng(0).normal(size=(2, 7))
    assert np.allclose(f(a, b), f(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)[None])[0].numpy(), atol=1e-5) and torch.equal(f.z, p.z)


def test_the_rival_learns_from_the_same_evidence(case):
    s, O, p = case
    X = LO.seated(bent_op, O[:6])
    n = LO.network(*X, seconds=0, steps=60, least=2)
    with torch.no_grad():
        v, u = float(LO.explained(n, *LO.seated(bent_op, O[6:]))), float(LO.explained(LO.Net(5), *LO.seated(bent_op, O[6:])))
    a, b = np.zeros(3), np.ones(3)
    assert v > u + 2 and n(a, b).shape == (3,)


def bent_op(x, b=None):
    return bent(x, b) if b is not None else torch.as_tensor(bent(x[..., 0].numpy(), x[..., 1].numpy()), dtype=torch.float32)


def test_ages_of_an_operation(case, monkeypatch):
    monkeypatch.setattr(LO, "FROM", 4)
    s, O, _ = case
    true = [(o.pairs[0], o.pairs[1]) for o in O]
    out = LO.ages(s, O, true, at=(1, 2, 4), tries=20)
    assert set(out) == {(n, a) for n in (1, 2, 4) for a in LO.ARMS} and out[1, "again"][0] is out[1, "climbed"][0] and isinstance(out[4, "loosened"][0], LO.Loose) and not isinstance(out[2, "loosened"][0], LO.Loose)
    assert all(v[1] > 0 for v in out.values()) and out[4, "network"][1] >= out[4, "loosened"][1]

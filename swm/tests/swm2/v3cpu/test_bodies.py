"""Exchange of one operation in a common state"""
import numpy as np
import pytest
import torch

from swm2.v3cpu import bodies as BO
from swm2.v3cpu import programs as PG
from swm2.v3cpu import relations as RE


def wave(a, b):
    return np.sin(2 * a + b)


@pytest.fixture(scope="module")
def case():
    r = np.random.default_rng(0)
    past = []
    for _ in range(3):
        X = r.normal(size=(64, 5))
        past.append((X, (wave(X[:, 3], X[:, 1]) > 0).astype(int), 2))
    x = r.normal(size=(32 + 200, 5))
    y = torch.as_tensor((wave(x[:, 3], x[:, 1]) > 0).astype(int))
    return past, x, {"y": y[None, :32], "k": torch.tensor([2]), "yq": y[None, 32:]}


def test_the_order_in_a_slot_is_found_and_programs_are_filled(case):
    past, x, _ = case
    assert BO.ordered(wave, [(1, 3)], past) == [(3, 1)] and BO.ordered(lambda a, b: wave(b, a), [(1, 3)], past) == [(1, 3)]
    g = [("mul", (BO.SLOT, 1, 3), 2), 4]
    assert BO.slots(g) == [frozenset((1, 3))] and BO.fill(g[0], {frozenset((1, 3)): (3, 1)}) == ("mul", (BO.SLOT, 3, 1), 2)
    a, b = BO.columns(wave, g, x, past, 6), BO.columns(lambda p, q: wave(q, p), g, x, past, 6)
    assert torch.equal(a, b) and np.allclose(a[0, :, 0].numpy(), PG.standard(wave(x[:, 3], x[:, 1]) * x[:, 2]), atol=1e-5) and not BO.columns(None, g, x, past, 6)[0, :, 0].any()


def test_only_the_body_differs(case):
    past, x, ep = case
    torch.manual_seed(0)
    m, g = RE.Relations(K=3, D=6).eval() if "D" in RE.Relations.__init__.__code__.co_varnames else RE.Relations(K=3).eval(), [(BO.SLOT, 1, 3)]
    D = m.D
    seen = {"reference": BO.columns(lambda a, b: a * b, g, x, past, D), "good": BO.columns(wave, g, x, past, D), "good, other name": BO.columns(wave, g, x, past, D), "none": BO.columns(None, g, x, past, D)}
    o = BO.fork(m, ep, seen, list(seen), "reference")
    assert o["good"] == o["good, other name"] and all(np.isfinite(list(v.values())).all() for v in o.values())
    assert o["good"]["new"] < o["reference"]["new"] and o["good"]["new"] < o["good"]["replay"]
    late = {k: v.clone() for k, v in seen.items()}
    late["good"][:, 8:32] = 0                                                                # replay never sees the rows after the eighth
    assert BO.fork(m, ep, late, ["good"], "reference")["good"]["replay"] == o["good"]["replay"]


def test_searching_again_does_not_lose_the_start_and_finds_more():
    from swm2.v3cpu import invent as IN
    from swm2.v3cpu import space as SP
    from test_stream import Lived
    torch.manual_seed(0)
    s = SP.train(0, steps=600, d=5, width=48).eval()
    O = [IN.Origin(Lived(lambda a, b: np.sqrt(a * a + b * b), 50 + j, T=4, n=32)) for j in range(3)]
    first = SP.Point(s, torch.randn(5, generator=torch.Generator().manual_seed(1)))
    a, l = SP.refind(s, O, first, tries=40, steps=8, wide=10)
    b, _ = SP.refind(s, O, first, tries=40, steps=8, wide=10)
    X = lambda op: float(SP.posterior(s, op, O, [0.0] * 3))
    assert torch.equal(a.z, b.z) and X(a) > X(first) + 5 and np.isfinite(l)

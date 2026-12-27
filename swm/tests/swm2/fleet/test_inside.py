"""Linear fits of written update functions, on the real engine with real practice problems, in double precision."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import inside as I  # noqa: E402
from test_parts import researcher, run  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402


def test_a_linear_function_is_reproduced_exactly_and_its_formula_found(monkeypatch):
    """A function that is linear by construction: fits per step and tensor, and the single fit, must give the same training as the function itself."""
    c, P = researcher()
    w, coef = c.bind(P), torch.tensor([0.3, -0.2, 0.0, 0.01, 0.05, 0.002], dtype=torch.float64)

    def linear(x, size, spread, g, mh, vh, a, P, scale, s):
        return I.seen(g, mh, vh, a, P, scale, s) @ coef, s
    whole = run(w)
    monkeypatch.setattr(F, "apply_written", linear)
    true = run(w)
    with I.Linear(2) as L:
        assert torch.equal(run(w), true)                                                     # writing down changes nothing
    fine, S = [I.solve(S, 1e-12) for S in L.sums], torch.stack([S.sum(1) for S in L.sums]).sum(0)
    one = I.solve(S, 1e-12)
    assert torch.allclose(one[:, [0, 1, 3, 4, 5]], coef[[0, 1, 3, 4, 5]].expand(2, -1), atol=1e-6) and I.explained(S, one) > 1 - 1e-9
    for f in (fine, one):
        with I.Linear(2, f):
            assert torch.allclose(run(w), true, atol=1e-6)
    assert not torch.allclose(true, whole, atol=1e-6) and F.apply_written is linear


def test_the_fit_of_a_real_function_is_not_exact_and_cutting_an_input_removes_only_it():
    c, P = researcher(noise=0.3)
    w = c.bind(P)
    with I.Linear(2) as L:
        a = run(w)
    fine = [I.solve(S) for S in L.sums]
    with I.Linear(2, fine):
        b = run(w)
    assert not torch.allclose(a, b, atol=1e-9)
    e = [float(I.explained(S, f)) for S, f in zip(L.sums, fine)]
    assert all(0 < x < 1 for x in e)
    assert torch.equal(run(I.cut(w, [])), a) and not torch.equal(run(I.cut(w, [I.D + h * F.SEES + 1 for h in range(F.HID)])), a)


def test_the_reading():
    import numpy as np
    r, g = lambda v: (v + 1e-4 * np.random.default_rng(int(v * 1e4)).normal(size=(8, 384))).tolist(), {k: 0.82 for k in I.ARMS}
    out = I.read({k: r(v) for k, v in dict(g, **{"no function": 0.85, "linear": 0.823, "one linear": 0.845}).items()})
    assert out["linear"]["reading"] == "keeps more than half" and out["one linear"]["reading"] == "keeps less than half" and abs(out["no function"]["costs"][0] - 0.03) < 1e-3
